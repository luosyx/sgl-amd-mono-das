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

    # Test distinct residuals, positions, slots and padded index-table rows.
    # Compare the batched K1 to eight singleton launches and the fused index
    # query/packing to DAS's unfused channel-wise FP8 and packed-FP4 path.
    from lightop.quant import per_token_quant_fp8
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope_hcu import (
        index_q_rope_pack_weights_hcu,
    )

    with (checkpoint / "model.safetensors.index.json").open() as index:
        ix_shard = json.load(index)["weight_map"]["layers.2.attn.indexer.wq_b.weight"]
    with safe_open(str(checkpoint / ix_shard), framework="pt") as f:
        stem = "layers.2.attn.indexer."
        iw = f.get_tensor(stem + "wq_b.weight").cuda()
        isc = f.get_tensor(stem + "wq_b.weight_scale_inv").cuda()
        hw = f.get_tensor(stem + "weights_proj.weight").cuda()
    dev, bf = "cuda", torch.bfloat16
    torch.manual_seed(938)
    res = torch.randn((8, 4, 5120), dtype=bf, device=dev)
    pending = torch.randn((8, 5120), dtype=bf, device=dev)
    prev, post = torch.randn((2, 8, 4), device=dev)
    comb = torch.randn((8, 4, 4), device=dev)
    freqs = torch.polar(
        torch.ones((32, 32), device=dev), torch.randn((32, 32), device=dev)
    )
    positions = torch.arange(3, 27, 3, device=dev)
    slots = torch.arange(3, 27, 3, device=dev, dtype=torch.int32)
    window = torch.arange(8 * 134, dtype=torch.int32, device=dev).view(8, 134)[:, :128]
    top = torch.arange(8 * 520, dtype=torch.int32, device=dev).view(8, 520)[:, :512]
    win_len = torch.arange(2, 10, dtype=torch.int32, device=dev)
    top_len = torch.arange(1, 9, dtype=torch.int32, device=dev)
    iq = torch.empty((8, 32, 64), device=dev, dtype=torch.int8)
    iqs = torch.empty((8, 32), device=dev, dtype=torch.int32)
    weights = torch.empty((8, 32), device=dev)
    iq_ptrs = torch.tensor(
        [t.data_ptr() for t in (iw, isc, hw, iq, iqs, weights)],
        dtype=torch.int64,
        device=dev,
    )

    def run_rows(start, end, cache):
        sl = slice(start, end)
        n = end - start
        nr = torch.empty_like(res[sl])
        cf = torch.empty(n * 24, device=dev)
        x = torch.empty((n, 5120), device=dev, dtype=bf)
        qr = torch.empty((n, 1280), device=dev, dtype=bf)
        q = torch.empty((n, 4096), device=dev, dtype=bf)
        scratch = torch.empty((n, 100000), device=dev, dtype=torch.uint8)
        keys = torch.full((n, 640), -1, device=dev, dtype=torch.int32)
        lengths = torch.empty((n,), device=dev, dtype=torch.int32)
        params = (
            res[sl],
            pending[sl],
            prev[sl],
            post[sl],
            comb[sl],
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
            positions[sl],
            slots[sl],
            cache,
            nr,
            cf,
            x,
            qr,
            q,
            scratch,
        )
        idx = (window[sl], win_len[sl], top[sl], top_len[sl], keys, lengths)
        k1.launch_k1(
            *(t.data_ptr() for t in params),
            64,
            64 * 584,
            True,
            *(t.data_ptr() for t in idx),
            True,
            torch.cuda.current_stream(),
            n,
            window.stride(0),
            top.stride(0),
            iq_ptrs.data_ptr(),
            n > 4,
        )
        torch.cuda.synchronize()
        return (
            nr,
            torch.cat([v.view(n, -1) for v in cf.split([n * 4, n * 4, n * 16])], 1),
            x,
            qr,
            q,
            keys,
            lengths,
        )

    cache = torch.zeros((64 * 584,), device=dev, dtype=torch.uint8)
    single_cache = torch.zeros_like(cache)
    actual = run_rows(0, 8, cache)
    serial = [run_rows(i, i + 1, single_cache) for i in range(8)]
    for x, refs in zip(actual, zip(*serial)):
        torch.testing.assert_close(x, torch.cat(refs), rtol=0, atol=0)
    assert torch.equal(cache, single_cache)
    act, sf = per_token_quant_fp8(actual[3])
    projected = (
        (act.float() @ iw.float().T) * (sf.reshape(8, 1) * isc.flatten())
    ).bfloat16()
    raw = (actual[2].float() @ hw.float().T).bfloat16()
    expected = index_q_rope_pack_weights_hcu(
        projected.reshape(8, 32, 128), freqs, positions, raw, 1 / 64
    )
    ref_iq, ref_sf, ref_w = expected
    assert torch.equal(iqs.view(-1), ref_sf.view(-1))
    changed = (iq.flatten() != ref_iq.flatten()).float().mean().item()
    rel = ((weights - ref_w).norm() / ref_w.norm()).item()
    assert changed < 0.001 and rel < 0.005, (changed, rel)
    print(
        f"BS8 K1 equals eight BS1 launches; index query byte mismatch fraction={changed:.6g}, head weight relative error={rel:.6g}"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    check(parser.parse_args().checkpoint)
