# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import torch
from safetensors import safe_open

from sgl_amd_mono.deepseek_v41.gfx938 import k1


def check(checkpoint):
    import json

    with (checkpoint / "model.safetensors.index.json").open() as index:
        shard = json.load(index)["weight_map"]["layers.0.attn.wq_a.weight"]
    p = str(checkpoint / shard)
    with safe_open(p, framework="pt") as f:

        def w(n):
            return f.get_tensor("layers.0." + n).cuda()

        def part(n):
            return f.get_slice("layers.0." + n)[:4096].cuda()

        a = torch.cat((w("attn.wq_a.weight"), w("attn.wkv.weight")))
        ascale = torch.cat(
            (w("attn.wq_a.weight_scale_inv"), w("attn.wkv.weight_scale_inv"))
        )
        b = part("attn.wq_b.weight")
        bscale = part("attn.wq_b.weight_scale_inv")
        fn = w("hc_attn_fn")
        hscale = w("hc_attn_scale")
        base = w("hc_attn_base")
        qnorm = w("attn.q_norm.weight")
        knorm = w("attn.kv_norm.weight")
        norm = w("attn_norm.weight")

    def run(fold):
        dev = "cuda"
        torch.manual_seed(42)

        def zeros(n, dtype=torch.float32):
            return torch.zeros(n, dtype=dtype, device=dev)

        bf = torch.bfloat16
        res = torch.randn(4, 5120, device=dev, dtype=bf)
        prev = zeros(4)
        prev[0] = 1
        pending = zeros(5120, bf)
        post = zeros(4)
        comb = zeros(16)
        freqs = torch.polar(
            torch.ones(2, 32, device=dev), torch.randn(2, 32, device=dev)
        ).view(torch.float32)
        pos = torch.tensor([1], device=dev)
        slot = torch.tensor([3], device=dev, dtype=torch.int32)
        cache = zeros(64 * 584, torch.uint8)
        newres = torch.empty_like(res)
        coeff = zeros(24)
        normalized = zeros(5120, bf)
        qr = zeros(1280, bf)
        q = zeros(4096, bf)
        scratch = zeros(20000, torch.uint8)
        args = (
            res,
            pending,
            prev,
            post,
            comb,
            fn,
            hscale,
            base,
            norm,
            a,
            ascale,
            b,
            bscale,
            qnorm,
            knorm,
            freqs,
            pos,
            slot,
            cache,
            newres,
            coeff,
            normalized,
            qr,
            q,
            scratch,
        )
        sw_idx = torch.arange(128, device=dev, dtype=torch.int32)
        top_idx = torch.arange(512, device=dev, dtype=torch.int32)
        sw_len = torch.tensor([4], device=dev, dtype=torch.int32)
        top_len = torch.tensor([2], device=dev, dtype=torch.int32)
        keys = torch.full((640,), -1, device=dev, dtype=torch.int32)
        lens = torch.zeros_like(sw_len)
        if fold:
            prev.copy_(torch.softmax(torch.randn_like(prev), 0))
            pending.normal_()
            post.normal_()
            comb.view(4, 4).copy_(torch.eye(4, device=dev))
        k1.launch_k1(
            *(t.data_ptr() for t in args),
            64,
            cache.numel(),
            fold,
            *(x.data_ptr() for x in (sw_idx, sw_len, top_idx, top_len, keys, lens)),
            True,
            torch.cuda.current_stream(),
        )
        torch.cuda.synchronize()
        expected_res = (
            (res.float() + post[:, None] * pending.float()).bfloat16() if fold else res
        )
        assert torch.equal(newres, expected_res)
        assert lens.item() == 6 and keys[:6].tolist() == [
            -2147483648,
            -2147483647,
            0,
            1,
            2,
            3,
        ]

        def norm_ref(x, w):
            return (
                x.float() * torch.rsqrt(x.float().square().mean() + 1e-20) * w.float()
            ).bfloat16()

        def project(x, w, scale):
            from lightop.quant import per_token_quant_fp8

            act, sf = per_token_quant_fp8(x.reshape(1, -1))
            return (
                (w.float() @ act.flatten().float()) * (sf.reshape(()) * scale.flatten())
            ).bfloat16()

        x = norm_ref((prev[:, None] * expected_res.float()).sum(0).bfloat16(), norm)
        qkv = project(x, a, ascale)
        qrref = norm_ref(qkv[:1280], qnorm)
        ref = project(qrref, b, bscale).reshape(8, 512)
        rope = (
            torch.view_as_complex(ref[:, 448:].float().reshape(8, 32, 2))
            * torch.view_as_complex(freqs.reshape(2, 32, 2))[1]
        )
        ref[:, 448:] = torch.view_as_real(rope).flatten(1).bfloat16()
        for name, z, expected in [
            ("normalized", normalized, x),
            ("qr", qr, qrref),
            ("q", q, ref.flatten()),
        ]:
            err = (
                torch.linalg.norm(z.float() - expected.float())
                / torch.linalg.norm(expected.float())
            ).item()
            print(name, err, flush=True)
            assert err < 0.005
        mixed = (
            fn
            @ expected_res.flatten().float()
            * torch.rsqrt(expected_res.flatten().float().square().mean() + 1e-20)
        )
        pre = (mixed[:4] * hscale[0] + base[:4]).sigmoid() + 1e-6
        post_ref = (mixed[4:8] * hscale[1] + base[4:8]).sigmoid() * 2
        matrix = (mixed[8:] * hscale[2] + base[8:]).view(4, 4).softmax(1) + 1e-6
        matrix = matrix / (matrix.sum(0) + 1e-6)
        for _ in range(19):
            matrix = matrix / (matrix.sum(1, keepdim=True) + 1e-6)
            matrix = matrix / (matrix.sum(0) + 1e-6)
        torch.testing.assert_close(
            coeff, torch.cat((pre, post_ref, matrix.flatten())), atol=1e-6, rtol=1e-5
        )
        kv = qkv[1280:].float()
        kv = kv * torch.rsqrt(kv.square().mean() + 1e-20) * knorm.float()
        kv_rope = (
            torch.view_as_real(
                torch.view_as_complex(kv[448:].reshape(32, 2))
                * torch.view_as_complex(freqs.reshape(2, 32, 2))[1]
            )
            .flatten()
            .bfloat16()
        )
        nope = kv[:448].reshape(7, 64)
        exponent = (nope.abs().amax(1).clamp(min=1e-4) / 448).log2().ceil()
        expected_page = torch.zeros_like(cache)
        expected_page[1728:2176] = (
            (nope * torch.exp2(-exponent)[:, None])
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .flatten()
        )
        expected_page[2176:2304] = kv_rope.view(torch.uint8)
        expected_page[64 * 576 + 24 : 64 * 576 + 31] = (exponent + 127).to(torch.uint8)
        assert torch.equal(cache, expected_page)

    run(False)
    run(True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    check(parser.parse_args().checkpoint)
