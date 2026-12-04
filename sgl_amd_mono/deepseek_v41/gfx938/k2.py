# SPDX-License-Identifier: Apache-2.0
"""One K2 launch for attention, both output projections, the FFN and both TP sums."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import math as fm

from .collective import reduce_partial
from .device import (
    SCRATCH_BYTES,
    activation_scales,
    bf,
    build_keys,
    f8,
    f32,
    load,
    pack_f8,
    round_bf,
    store,
    wave_max,
    wave_sum,
)
from .k1 import _norm_quant, _seam


def _key(payload, scales, col):
    exponent = fx.Int32(load(scales, col // 64, fx.Uint8)) & 255
    return f8(payload, col) * fx.Float32(exponent - 127).exp2()


@flyc.jit
def _attend(
    q,
    swa,
    extra,
    keys,
    lengths,
    sw_page,
    sw_stride,
    ext_page,
    ext_stride,
    sink,
    freq,
    pos,
    scale,
    out,
    logits,
    tid,
):
    head, lane = tid // 64, tid % 64
    count = load(lengths, 0, fx.Int32)
    peak = f32(sink, head)
    for j in range(count):
        key = load(keys, j, fx.Int32)
        if key != -1:
            slot = key & 0x7FFFFFFF
            cp = key < 0
            size = fx.Int32(cp.select(ext_page, sw_page))
            stride = fx.Int64(cp.select(ext_stride, sw_stride))
            base = fx.Int64(cp.select(extra, swa)) + fx.Int64(slot // size) * stride
            row = slot % size
            payload = base + fx.Int64(row * 576)
            scales = base + fx.Int64(size * 576 + row * 8)
            dot = fx.Float32(0)
            for part in fx.range_constexpr(7):
                col = part * 64 + lane
                dot = dot + bf(q, head * 512 + col) * _key(payload, scales, col)
            dot = dot + bf(q, head * 512 + 448 + lane) * bf(payload + 448, lane)
            z = wave_sum(dot) * scale
            peak = peak.maximumf(z)
            if lane == 0:
                store(logits, head * 640 + j, z, fx.Float32)
    fx.gpu.barrier()
    denom = ((f32(sink, head) - peak) * fx.Float32(1.4426950408889634)).exp2()
    for j in range(count):
        if load(keys, j, fx.Int32) != -1:
            v = (
                (f32(logits, head * 640 + j) - peak) * fx.Float32(1.4426950408889634)
            ).exp2()
            denom = denom + v
            if lane == 0:
                store(logits, head * 640 + j, v, fx.Float32)
    fx.gpu.barrier()
    for part in fx.range_constexpr(8):
        total = fx.Float32(0)
        for j in range(count):
            key = load(keys, j, fx.Int32)
            if key != -1:
                slot = key & 0x7FFFFFFF
                cp = key < 0
                size = fx.Int32(cp.select(ext_page, sw_page))
                stride = fx.Int64(cp.select(ext_stride, sw_stride))
                base = fx.Int64(cp.select(extra, swa)) + fx.Int64(slot // size) * stride
                row = slot % size
                payload = base + fx.Int64(row * 576)
                if fx.const_expr(part < 7):
                    v = _key(
                        payload, base + fx.Int64(size * 576 + row * 8), part * 64 + lane
                    )
                else:
                    v = bf(payload + 448, lane)
                total = total + v * f32(logits, head * 640 + j)
        v = round_bf(total / denom)
        if fx.const_expr(part == 7):
            freq_row = freq + load(pos, 0, fx.Int64) * 256
            mate = v.shuffle_xor(1, 64)
            sin = f32(freq_row, lane | 1)
            delta = fx.Float32((lane % 2 == 0).select(mate * sin, -mate * sin))
            v = v * f32(freq_row, lane & ~1) + delta
        store(out, head * 512 + part * 64 + lane, v, fx.BFloat16)
    fx.gpu.barrier()


@flyc.jit
def _quant(x, width, xq, xs, tmp, tid):
    peak = fx.Float32(0)
    for tile in range((width + 511) // 512):
        i = tile * 512 + tid
        if i < width:
            v = bf(x, i)
            peak = peak.maximumf(v.maximumf(-v))
    peak = wave_max(peak)
    if tid % 64 == 0:
        store(tmp, tid // 64, peak, fx.Float32)
    fx.gpu.barrier()
    peak = f32(tmp, tid % 8)
    for delta in (4, 2, 1):
        peak = peak.maximumf(peak.shuffle_xor(delta, 64))
    scale, inv_scale = activation_scales(peak)
    if tid == 0:
        store(xs, 0, scale, fx.Float32)
    for tile in range((width + 511) // 512):
        i = tile * 512 + tid
        if i < width:
            store(xq, i, pack_f8(bf(x, i) * inv_scale), fx.Uint8)
    fx.gpu.barrier()


@flyc.jit
def _linear(xq, xs, weight, ws, out, width, rows, tid):
    lane = tid % 64
    for tile in range(rows // 8):
        row = tile * 8 + tid // 64
        acc = fx.Float32(0)
        for chunk in range(width // 64):
            col = chunk * 64 + lane
            acc = acc + f8(xq, col) * f8(weight, row * width + col)
        if fx.const_expr(width % 64):  # noqa: SIM102 (compile out the tail)
            if lane < width % 64:
                col = (width // 64) * 64 + lane
                acc = acc + f8(xq, col) * f8(weight, row * width + col)
        acc = wave_sum(acc)
        if lane == 0:
            store(out, row, acc * (f32(xs, 0) * f32(ws, row)), fx.BFloat16)
    fx.gpu.barrier()


@flyc.jit
def _route(x, gate, bias, scores, ordered, picks, weights, tid):
    wave, lane = tid // 64, tid % 64
    for tile in range(48):
        expert = tile * 8 + wave
        accum = fx.Float32(0)
        for chunk in range(80):
            i = chunk * 64 + lane
            accum = accum + bf(x, i) * bf(gate, expert * 5120 + i)
        logit = round_bf(wave_sum(accum))
        if lane == 0:
            stable = fx.Float32((logit > 20.0).select(logit, fm.log1p(fm.exp(logit))))
            score = fx.Float32(fm.sqrt(stable))
            store(scores, expert, score, fx.Float32)
            store(ordered, expert, score + f32(bias, expert), fx.Float32)
    fx.gpu.barrier()
    if tid == 0:
        total = fx.Float32(0)
        for k in range(6):
            best = fx.Float32(-float("inf"))
            index = fx.Int32(0)
            for e in range(384):
                v = f32(ordered, e)
                index = fx.Int32((v > best).select(fx.Int32(e), index))
                best = best.maximumf(v)
            store(picks, k, index, fx.Int32)
            store(ordered, index, fx.Float32(-float("inf")), fx.Float32)
            total = total + f32(scores, index)
        for k in range(6):
            index = load(picks, k, fx.Int32)
            store(weights, k, f32(scores, index) / total * fx.Float32(1.5), fx.Float32)
    fx.gpu.barrier()


@flyc.kernel(known_block_size=[512, 1, 1])
def dsv41_mono_k2_gfx938(
    q: fx.Int64,
    swa: fx.Int64,
    extra: fx.Int64,
    keys: fx.Int64,
    lengths: fx.Int64,
    sw_page: fx.Int32,
    sw_stride: fx.Int64,
    ext_page: fx.Int32,
    ext_stride: fx.Int64,
    sink: fx.Int64,
    freq: fx.Int64,
    pos: fx.Int64,
    scale: fx.Float32,
    wo_a: fx.Int64,
    wo_as: fx.Int64,
    wo_b: fx.Int64,
    wo_bs: fx.Int64,
    res: fx.Int64,
    attn_coeff: fx.Int64,
    fn: fx.Int64,
    hscale: fx.Int64,
    hbase: fx.Int64,
    norm: fx.Int64,
    gate: fx.Int64,
    bias: fx.Int64,
    experts: fx.Int64,
    peers: fx.Int64,
    rank: fx.Int32,
    tp: fx.Constexpr[int],
    gen: fx.Int64,
    new_res: fx.Int64,
    coeff: fx.Int64,
    out: fx.Int64,
    scratch: fx.Int64,
    sw_idx: fx.Int64,
    sw_len: fx.Int64,
    top_idx: fx.Int64,
    top_len: fx.Int64,
    slot: fx.Int64,
    refresh: fx.Constexpr[bool],
    rows: fx.Int32,
    sw_row_stride: fx.Int32,
    top_row_stride: fx.Int32,
):
    tid = fx.thread_idx.x
    row = fx.Int64(fx.block_idx.x)
    q = q + row * 8192
    keys = keys + row * 640 * 4
    lengths = lengths + row * 4
    pos = pos + row * 8
    res = res + row * 40960
    new_res = new_res + row * 40960
    out = out + row * 10240
    scratch = scratch + row * SCRATCH_BYTES
    sw_idx = sw_idx + row * sw_row_stride * 4
    top_idx = top_idx + row * top_row_stride * 4
    sw_len = sw_len + row * 4
    top_len = top_len + row * 4
    slot = slot + row * 4
    # Scratch regions are reused only after all waves finish the previous stage.
    logits = scratch
    partial = logits + 8 * 640 * 4
    x = partial + 128
    normed = x + 5120 * 2
    xq = normed + 5120 * 2
    xs = xq + 5120
    hidden = xs + 64
    mids = hidden + 5120 * 2
    midq = mids + 7 * 288 * 2
    midsf = midq + 7 * 288
    scores = midsf + 64
    ordered = scores + 384 * 4
    picks = ordered + 384 * 4
    weights = picks + 64
    if fx.const_expr(refresh):
        build_keys(
            sw_idx,
            sw_len,
            top_idx,
            top_len,
            keys,
            lengths,
            tid,
            load(slot, 0, fx.Int32) >= 0,
        )
    _attend(
        q,
        swa,
        extra,
        keys,
        lengths,
        sw_page,
        sw_stride,
        ext_page,
        ext_stride,
        sink,
        freq,
        pos,
        scale,
        x,
        logits,
        tid,
    )
    _quant(x, 4096, xq, xs, partial, tid)
    _linear(xq, xs, wo_a, wo_as, hidden, 4096, 1024, tid)
    _quant(hidden, 1024, xq, xs, partial, tid)
    _linear(xq, xs, wo_b, wo_bs, hidden, 1024, 5120, tid)
    reduce_partial(hidden, peers, rank, tp, 0, gen, tid)
    _seam(
        res,
        hidden,
        attn_coeff + row * 16,
        attn_coeff + (rows + row) * 16,
        attn_coeff + rows * 32 + row * 64,
        new_res,
        x,
        fn,
        hscale,
        hbase,
        coeff,
        rows,
        partial,
        tid,
        True,
    )
    _norm_quant(x, norm, normed, xq, xs, 5120, tid, partial)
    _route(normed, gate, bias, scores, ordered, picks, weights, tid)
    # Six routed experts and the shared expert in slot 384. Each has six
    # addresses: gate weight/scale, up weight/scale and down weight/scale.
    for pick in range(7):
        expert = fx.Int32(384)
        if pick < 6:
            expert = load(picks, pick, fx.Int32)
        ptrs = experts + fx.Int64(expert * 48)
        _linear(
            xq, xs, load(ptrs, 0, fx.Int64), load(ptrs, 1, fx.Int64), x, 5120, 288, tid
        )
        _linear(
            xq,
            xs,
            load(ptrs, 2, fx.Int64),
            load(ptrs, 3, fx.Int64),
            hidden,
            5120,
            288,
            tid,
        )
        if tid < 288:
            g = -(-bf(x, tid)).maximumf(fx.Float32(-10))
            up = (-(-bf(hidden, tid)).maximumf(fx.Float32(-10))).maximumf(
                fx.Float32(-10)
            )
            act = round_bf(
                g / (fx.Float32(1) + (-g * fx.Float32(1.4426950408889634)).exp2())
            )
            store(mids, pick * 288 + tid, act * up, fx.BFloat16)
        fx.gpu.barrier()
        _quant(
            mids + pick * 576, 288, midq + pick * 288, midsf + pick * 4, partial, tid
        )
    # Accumulate routed outputs in FP32; round only once before the TP sum.
    sums = logits
    for tile in range(10):
        store(sums, tile * 512 + tid, fx.Float32(0), fx.Float32)
    fx.gpu.barrier()
    for pick in range(7):
        expert = fx.Int32(384)
        factor = fx.Float32(1)
        if pick < 6:
            expert = load(picks, pick, fx.Int32)
            factor = f32(weights, pick)
        ptrs = experts + fx.Int64(expert * 48)
        _linear(
            midq + pick * 288,
            midsf + pick * 4,
            load(ptrs, 4, fx.Int64),
            load(ptrs, 5, fx.Int64),
            hidden,
            288,
            5120,
            tid,
        )
        for tile in range(10):
            i = tile * 512 + tid
            store(sums, i, f32(sums, i) + bf(hidden, i) * factor, fx.Float32)
        fx.gpu.barrier()
    for tile in range(10):
        i = tile * 512 + tid
        store(out, i, f32(sums, i), fx.BFloat16)
    fx.gpu.barrier()
    reduce_partial(out, peers, rank, tp, 1, gen, tid)


@flyc.jit
def launch_k2(
    q: fx.Int64,
    swa: fx.Int64,
    extra: fx.Int64,
    keys: fx.Int64,
    lengths: fx.Int64,
    sw_page: fx.Int32,
    sw_stride: fx.Int64,
    ext_page: fx.Int32,
    ext_stride: fx.Int64,
    sink: fx.Int64,
    freq: fx.Int64,
    pos: fx.Int64,
    scale: fx.Float32,
    wo_a: fx.Int64,
    wo_as: fx.Int64,
    wo_b: fx.Int64,
    wo_bs: fx.Int64,
    res: fx.Int64,
    attn_coeff: fx.Int64,
    fn: fx.Int64,
    hscale: fx.Int64,
    hbase: fx.Int64,
    norm: fx.Int64,
    gate: fx.Int64,
    bias: fx.Int64,
    experts: fx.Int64,
    peers: fx.Int64,
    rank: fx.Int32,
    tp: fx.Constexpr[int],
    gen: fx.Int64,
    new_res: fx.Int64,
    coeff: fx.Int64,
    out: fx.Int64,
    scratch: fx.Int64,
    sw_idx: fx.Int64,
    sw_len: fx.Int64,
    top_idx: fx.Int64,
    top_len: fx.Int64,
    slot: fx.Int64,
    refresh: fx.Constexpr[bool],
    stream: fx.Stream,
    rows: fx.Int32 = 1,
    sw_row_stride: fx.Int32 = 0,
    top_row_stride: fx.Int32 = 0,
):
    dsv41_mono_k2_gfx938(
        q,
        swa,
        extra,
        keys,
        lengths,
        sw_page,
        sw_stride,
        ext_page,
        ext_stride,
        sink,
        freq,
        pos,
        scale,
        wo_a,
        wo_as,
        wo_b,
        wo_bs,
        res,
        attn_coeff,
        fn,
        hscale,
        hbase,
        norm,
        gate,
        bias,
        experts,
        peers,
        rank,
        tp,
        gen,
        new_res,
        coeff,
        out,
        scratch,
        sw_idx,
        sw_len,
        top_idx,
        top_len,
        slot,
        refresh,
        rows,
        sw_row_stride,
        top_row_stride,
    ).launch(grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
