# SPDX-License-Identifier: Apache-2.0
"""Compare K2 on one, two or eight physical ranks with a channel-wise FP8 reference.

Run under torchrun to cover the two reductions inside K2. Each rank reads
its own TP8 checkpoint slices. The eight-rank case spans the whole layer.
"""

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.deepseek_v41.gfx938 import k2
from sgl_amd_mono.deepseek_v41.gfx938.collective import NBYTES


def peer_reference(value, world):
    if world == 1:
        return value
    row = value.cpu()
    partials = [torch.empty_like(row) for _ in range(world)]
    dist.all_gather(partials, row)
    result = torch.zeros_like(row, dtype=torch.float32)
    for partial in partials:
        result += partial.float()
    return result.to(device=value.device, dtype=value.dtype)


def project(x, weight, scale):
    from lightop.quant import per_token_quant_fp8

    act, act_scale = per_token_quant_fp8(x.reshape(1, -1))
    return (
        (weight.float() @ act.flatten().float())
        * (act_scale.reshape(()) * scale.flatten())
    ).bfloat16()


def check(checkpoint):
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    assert world in (1, 2, 4, 8)
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("gloo")
    torch.manual_seed(37)
    device = torch.device("cuda", rank)

    def rand(shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, device=device)

    with (checkpoint / "model.safetensors.index.json").open() as f:
        names = json.load(f)["weight_map"]
    shard = names["layers.0.attn.wo_a.weight"]
    # Every parameter of the first transformer layer lives in this shard.
    assert all(
        file == shard for name, file in names.items() if name.startswith("layers.0.")
    )
    heads = slice(8 * rank, 8 * (rank + 1))
    rows = slice(1024 * rank, 1024 * (rank + 1))
    intermediate = slice(288 * rank, 288 * (rank + 1))
    with safe_open(str(checkpoint / shard), framework="pt") as f:

        def get(name, selection=slice(None)):
            return f.get_slice("layers.0." + name)[selection].to(device).contiguous()

        gate = get("ffn.gate.weight")
        bias = get("ffn.gate.bias")
        hs, hb, fn = get("hc_ffn_scale"), get("hc_ffn_base"), get("hc_ffn_fn")
        norm = get("ffn_norm.weight")
        wa, ws = get("attn.wo_a.weight", rows), get("attn.wo_a.weight_scale_inv", rows)
        wb, bs = (
            get("attn.wo_b.weight", (slice(None), rows)),
            get("attn.wo_b.weight_scale_inv"),
        )
        sink = get("attn.attn_sink", heads)

        q = rand(4096).roll(31 * rank)
        payload = rand((64, 512))
        record = torch.empty(64, 576, device=device, dtype=torch.uint8)
        record[:, :448] = payload[:, :448].to(torch.float8_e4m3fn).view(torch.uint8)
        record[:, 448:] = payload[:, 448:].contiguous().view(torch.uint8)
        # Read two differently sized, padded pages and a masked sparse index.
        n_extra, n_swa = 7, 10

        def cache(page_size, records):
            stride = page_size * 584 + 256
            pages = torch.zeros((2, stride), device=device, dtype=torch.uint8)
            pages[1, : page_size * 576].view(page_size, 576)[: len(records)] = records
            pages[1, page_size * 576 : page_size * 584] = 127
            return pages

        extra = cache(32, record[:n_extra])
        swa = cache(64, record[n_extra : n_extra + n_swa])
        sparse_slots = torch.tensor(
            [32 + i for i in range(n_extra)] + [-1], device=device, dtype=torch.int32
        )
        window_slots = torch.arange(64, 64 + n_swa, device=device, dtype=torch.int32)

        def count(n):
            return torch.tensor([n], device=device, dtype=torch.int32)

        sparse_len, window_len = count(n_extra + 1), count(n_swa)
        freq = torch.polar(
            torch.ones(2, 32, device=device), torch.randn(2, 32, device=device)
        ).view(torch.float32)
        res = rand((4, 5120))
        ac = rand(24, torch.float32)
        ac[8:] = torch.eye(4, device=device).flatten()
        kv = torch.cat(
            (
                record[:17, :448].view(torch.float8_e4m3fn).float(),
                record[:17, 448:].contiguous().view(torch.bfloat16).float(),
            ),
            1,
        )
        logits = (q.view(8, 512).float() @ kv.T) * 512**-0.5
        attn = (
            torch.cat((logits, sink[:, None]), 1).softmax(-1)[:, :-1] @ kv
        ).bfloat16()
        freqc = torch.view_as_complex(freq.reshape(2, 32, 2))[1]
        attn[:, 448:] = (
            torch.view_as_real(
                torch.view_as_complex(attn[:, 448:].float().reshape(8, 32, 2))
                * freqc.conj()
            )
            .flatten(1)
            .bfloat16()
        )
        attention_out = peer_reference(
            project(project(attn.flatten(), wa, ws), wb, bs), world
        )
        ref_res = (
            ac[4:8, None] * attention_out.float() + ac[8:].view(4, 4).T @ res.float()
        ).bfloat16()
        collapsed = (ref_res.float() * ac[:4, None]).sum(0).bfloat16()
        x = (
            collapsed.float()
            * torch.rsqrt(collapsed.float().square().mean() + 1e-20)
            * norm.float()
        ).bfloat16()
        routing = torch.nn.functional.softplus(
            (gate.float() @ x.float()).bfloat16().float()
        ).sqrt()
        ordered = (routing + bias).topk(12).indices.tolist()
        chosen = ordered[:6]
        ratios = 1.5 * routing[chosen] / routing[chosen].sum()

        def expert(tag):
            values = []
            for name in ("w1", "w3", "w2"):
                stem = f"ffn.{tag}.{name}"
                values.extend(
                    (
                        get(
                            stem + ".weight",
                            (slice(None), intermediate)
                            if name == "w2"
                            else intermediate,
                        ),
                        get(
                            stem + ".weight_scale_inv",
                            slice(None) if name == "w2" else intermediate,
                        ),
                    )
                )
            return values

        # Read the actual selected experts and nearby competitors. Zero-weight
        # entries make an unexpected router choice a numerical test failure.
        routed = {i: expert(f"experts.{i}") for i in ordered}
        shared = expert("shared_experts")
    empty_expert = [torch.zeros_like(t) for t in shared]
    table = torch.tensor(
        [[t.data_ptr() for t in routed.get(i, empty_expert)] for i in range(384)]
        + [[t.data_ptr() for t in shared]],
        device=device,
    )

    def moe(weights):
        gu = project(x, *weights[:2]).clamp(max=10)
        up = project(x, *weights[2:4]).clamp(-10, 10)
        return project((torch.nn.functional.silu(gu) * up).bfloat16(), *weights[4:])

    ref_out = peer_reference(
        (
            moe(shared).float()
            + sum(weight * moe(routed[i]).float() for weight, i in zip(ratios, chosen))
        ).bfloat16(),
        world,
    )
    if world > 1:
        peer = PeerBuffer(8 * NBYTES, dist.group.WORLD, rank, world, device)
        addresses = peer.addresses
    else:
        local = torch.zeros(8 * NBYTES, device=device, dtype=torch.uint8)
        addresses = torch.tensor([local.data_ptr()], device=device)

    def launch(qs, rs, cs, positions, win, win_len, extra_idx, extra_len, generation):
        rows = qs.shape[0]
        # mHC coefficients are three contiguous planes, as consumed by the DAS glue.
        attn_coeff = torch.cat(
            [t.contiguous().flatten() for t in cs.split([4, 4, 16], dim=1)]
        )
        fc = torch.empty_like(attn_coeff)
        newres = torch.empty_like(rs)
        out = torch.empty((rows, 5120), device=device, dtype=torch.bfloat16)
        scratch = torch.empty((rows, 100000), device=device, dtype=torch.uint8)
        keys = torch.empty((rows, 640), device=device, dtype=torch.int32)
        length = torch.empty_like(win_len)
        slots = torch.ones_like(win_len)

        def ptrs(*ts):
            return tuple(t.data_ptr() for t in ts)

        k2.launch_k2(
            *ptrs(qs, swa, extra, keys, length),
            64,
            swa.stride(0),
            32,
            extra.stride(0),
            *ptrs(sink, freq, positions),
            512**-0.5,
            *ptrs(
                wa,
                ws,
                wb,
                bs,
                rs,
                attn_coeff,
                fn,
                hs,
                hb,
                norm,
                gate,
                bias,
                table,
                addresses,
            ),
            rank,
            world,
            generation,
            *ptrs(newres, fc, out, scratch, win, win_len, extra_idx, extra_len, slots),
            True,
            torch.cuda.current_stream(),
            rows,
            win.stride(0),
            extra_idx.stride(0),
        )
        torch.cuda.synchronize()
        pieces = fc.split([rows * 4, rows * 4, rows * 16])
        return newres, torch.cat([v.view(rows, -1) for v in pieces], 1), out

    qs = torch.stack([q.roll(i * 64) for i in range(8)])
    rs = torch.stack([res.roll(i * 107, dims=-1) for i in range(8)])
    cs = torch.stack([ac.roll(i % 4) for i in range(8)])
    positions = torch.arange(1, 9, device=device) % 2
    win = window_slots.repeat(8, 1)
    extra_idx = sparse_slots.repeat(8, 1)
    win_len = (
        window_len.expand(8).contiguous()
        - torch.arange(8, device=device, dtype=torch.int32) % 3
    )
    extra_len = (
        sparse_len.expand(8).contiguous()
        - torch.arange(8, device=device, dtype=torch.int32) % 2
    )
    args = (qs, rs, cs, positions, win, win_len, extra_idx, extra_len)
    singles = [launch(*(t[i : i + 1] for t in args), i + 1) for i in range(8)]
    batched = launch(*args, 9)
    for got, refs in zip(batched, zip(*singles)):
        torch.testing.assert_close(got, torch.cat(refs), rtol=0, atol=0)
    newres, _, out = (v[0] for v in batched)

    def relative(actual, expected):
        return (
            (actual.float() - expected.float()).norm() / expected.float().norm()
        ).item()

    res_error = relative(newres, ref_res)
    ffn_error = relative(out, ref_out)
    print(
        f"rank {rank}/{world} BS8 equals eight BS1 launches; real experts {chosen} residual rel={res_error:.6g} FFN rel={ffn_error:.6g}",
        flush=True,
    )
    assert res_error < 0.005 and ffn_error < 0.015
    if world > 1:
        dist.barrier()
        peer.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    check(parser.parse_args().checkpoint)
