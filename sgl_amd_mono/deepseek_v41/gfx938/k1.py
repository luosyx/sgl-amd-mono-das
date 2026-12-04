# SPDX-License-Identifier: Apache-2.0
"""Single-row TP8 K1. The attention seam and Q/KV front share one CTA.

One resident CTA is sufficient for the correctness path. All waves execute every
workgroup barrier. Scratch is private to the request and lives across the
stages; the next launch is the device-wide release before K2 reads KV.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T

from .device import (
    SCRATCH_BYTES,
    activation_scales,
    bf,
    build_keys,
    f8,
    f32,
    load,
    pack_f8,
    rms,
    round_bf,
    store,
    wave_max,
    wave_sum,
)


@flyc.jit
def _row_dot(x, w, row, width, lane):
    value = fx.Float32(0)
    for chunk in range(width // 64):
        i = chunk * 64 + lane
        value = value + f8(x, i) * f8(w, row * width + i)
    return wave_sum(value)


@flyc.jit
def _norm_quant(x, weight, normalized, xq, xs, width, tid, partial):
    # Eight waves reduce one token. The final partial wave is zero padded.
    sq = fx.Float32(0)
    for block in range((width + 511) // 512):
        i = block * 512 + tid
        if i < width:
            v = bf(x, i)
            sq = sq + v * v
    sq = wave_sum(sq)
    if tid % 64 == 0:
        store(partial, tid // 64, sq, fx.Float32)
    fx.gpu.barrier()
    p = f32(partial, tid % 8)
    for delta in (4, 2, 1):
        p = p + p.shuffle_xor(delta, 64)
    inv = rms(p, width)
    peak = fx.Float32(0)
    for block in range((width + 511) // 512):
        i = block * 512 + tid
        if i < width:
            v = round_bf(bf(x, i) * inv * bf(weight, i))
            store(normalized, i, v, fx.BFloat16)
            peak = peak.maximumf(v.maximumf(-v))
    peak = wave_max(peak)
    if tid % 64 == 0:
        store(partial, tid // 64, peak, fx.Float32)
    fx.gpu.barrier()
    peak = f32(partial, tid % 8)
    for delta in (4, 2, 1):
        peak = peak.maximumf(peak.shuffle_xor(delta, 64))
    scale, inv_scale = activation_scales(peak)
    if tid == 0:
        store(xs, 0, scale, fx.Float32)
    for block in range((width + 511) // 512):
        i = block * 512 + tid
        if i < width:
            store(xq, i, pack_f8(bf(normalized, i) * inv_scale), fx.Uint8)
    fx.gpu.barrier()


@flyc.jit
def _seam(
    res,
    pending,
    prev,
    post,
    comb,
    new_res,
    collapsed,
    fn,
    hscale,
    hbase,
    coeff,
    rows,
    partial,
    tid,
    fold,
):
    lane, wave = tid % 64, tid // 64
    for block in range(10):
        i = block * 512 + tid
        total = fx.Float32(0)
        for o in fx.range_constexpr(4):
            v = bf(res, o * 5120 + i)
            if fx.const_expr(fold):
                v = f32(post, o) * bf(pending, i)
                for h in fx.range_constexpr(4):
                    v = v + f32(comb, h * 4 + o) * bf(res, h * 5120 + i)
                v = round_bf(v)
            store(new_res, o * 5120 + i, v, fx.BFloat16)
            total = total + f32(prev, o) * v
        store(collapsed, i, total, fx.BFloat16)
    fx.gpu.barrier()
    for batch in range(3):
        j = batch * 8 + wave
        dot = fx.Float32(0)
        sq = fx.Float32(0)
        for chunk in range(320):
            i = chunk * 64 + lane
            v = bf(new_res, i)
            sq = sq + v * v
            dot = dot + v * f32(fn, j * 20480 + i)
        mixed = wave_sum(dot) * rms(wave_sum(sq), 20480)
        if lane == 0:
            group = fx.Int32(
                (j < 4).select(fx.Int32(0), (j < 8).select(fx.Int32(1), fx.Int32(2)))
            )
            store(partial, j, mixed * f32(hscale, group) + f32(hbase, j), fx.Float32)
    fx.gpu.barrier()
    if wave == 0:
        j = lane % 16
        z = f32(partial, 8 + j)
        m = z.maximumf(z.shuffle_xor(1, 64))
        m = m.maximumf(m.shuffle_xor(2, 64))
        c = ((z - m) * fx.Float32(1.4426950408889634)).exp2()
        t = c + c.shuffle_xor(1, 64)
        c = c / (t + t.shuffle_xor(2, 64)) + fx.Float32(1e-6)
        t = c + c.shuffle_xor(4, 64)
        c = c / (t + t.shuffle_xor(8, 64) + fx.Float32(1e-6))
        for iteration in range(19):
            t = c + c.shuffle_xor(1, 64)
            c = c / (t + t.shuffle_xor(2, 64) + fx.Float32(1e-6))
            t = c + c.shuffle_xor(4, 64)
            c = c / (t + t.shuffle_xor(8, 64) + fx.Float32(1e-6))
        if lane < 16:
            store(coeff, 8 * rows + fx.block_idx.x * 16 + lane, c, fx.Float32)
        if lane < 8:
            z = f32(partial, lane)
            logistic = fx.Float32(1) / (
                fx.Float32(1) + (-z * fx.Float32(1.4426950408889634)).exp2()
            )
            value = fx.Float32(
                (lane < 4).select(logistic + fx.Float32(1e-6), logistic * fx.Float32(2))
            )
            index = fx.Int32(
                (lane < 4).select(
                    fx.block_idx.x * 4 + lane, (rows + fx.block_idx.x) * 4 + lane - 4
                )
            )
            store(coeff, index, value, fx.Float32)
    fx.gpu.barrier()


def _fp4_code(x):
    mag = x.maximumf(-x)
    code = (
        fx.Int32(mag > 0.25)
        + fx.Int32(mag >= 0.75)
        + fx.Int32(mag > 1.25)
        + fx.Int32(mag >= 1.75)
        + fx.Int32(mag > 2.5)
        + fx.Int32(mag >= 3.5)
        + fx.Int32(mag > 5.0)
    )
    return code | (fx.Int32((x < 0) & (code != 0)) << 3)


def _decode_fp4(code):
    mag = code & 7
    twice = fx.Int32(
        (mag < 5).select(
            mag, (mag == 5).select(6, (mag == 6).select(fx.Int32(8), fx.Int32(12)))
        )
    )
    return fx.Float32(fx.Int32(((code & 8) != 0).select(-twice, twice))) * 0.5


def _group_peak(a, b):
    peak = a.maximumf(-a).maximumf(b.maximumf(-b))
    for delta in (8, 4, 2, 1):
        peak = peak.maximumf(peak.shuffle_xor(delta, 64))
    return peak


def _ceil_exp(x):
    bits = fx.Int32(llvm.bitcast(T.i32, x.ir_value()))
    return (bits >> 23) + fx.Int32((bits & 0x7FFFFF) != 0)


def _power_of_two(exponent):
    return fx.Float32(llvm.bitcast(T.f32, (exponent << 23).ir_value()))


@flyc.jit
def _index_query(ptrs, xq, xs, normalized, freq_row, tmp, tid):
    # At widths 5..8 AMD includes the index Q, its FP4 packing and head weights in K1.
    row = fx.Int64(fx.block_idx.x)
    lane, wave = tid % 64, tid // 64
    w, scales = load(ptrs, 0, fx.Int64), load(ptrs, 1, fx.Int64)
    head_w = load(ptrs, 2, fx.Int64)
    payload = load(ptrs, 3, fx.Int64) + row * 32 * 64
    scale_out = load(ptrs, 4, fx.Int64) + row * 32 * 4
    weights_out = load(ptrs, 5, fx.Int64) + row * 32 * 4
    for tile in range(512):
        channel = tile * 8 + wave
        dot = _row_dot(xq, w, channel, 1280, lane)
        if lane == 0:
            store(tmp, channel, dot * (f32(xs, 0) * f32(scales, channel)), fx.BFloat16)
    fx.gpu.barrier()
    for group in range(4):
        head = group * 8 + wave
        col = head * 128 + lane * 2
        a, b = bf(tmp, col), bf(tmp, col + 1)
        if lane >= 32:
            cos, sin = (
                f32(freq_row, (lane - 32) * 2),
                f32(freq_row, (lane - 32) * 2 + 1),
            )
            a, b = round_bf(a * cos - b * sin), round_bf(a * sin + b * cos)
        fake_exp = _ceil_exp(
            _group_peak(a, b).maximumf(fx.Float32(6 * 2.0**-126))
            * fx.Float32(1.0 / 6.0)
        )
        fake_scale = _power_of_two(fake_exp)
        a = round_bf(_decode_fp4(_fp4_code(a / fake_scale)) * fake_scale)
        b = round_bf(_decode_fp4(_fp4_code(b / fake_scale)) * fake_scale)
        exponent = _ceil_exp(
            (_group_peak(a, b) / fx.Float32(6)).maximumf(fx.Float32(1e-4))
        )
        scale = _power_of_two(exponent)
        store(
            payload,
            head * 64 + lane,
            _fp4_code(a / scale) | (_fp4_code(b / scale) << 4),
            fx.Uint8,
        )
        if lane % 16 == 0:
            store(scale_out, head * 4 + lane // 16, exponent, fx.Uint8)
        dot = fx.Float32(0)
        for chunk in range(80):
            i = chunk * 64 + lane
            dot = dot + bf(normalized, i) * bf(head_w, head * 5120 + i)
        dot = wave_sum(dot)
        if lane == 0:
            store(
                weights_out,
                head,
                round_bf(round_bf(dot) * fx.Float32(1.0 / 64.0)),
                fx.Float32,
            )


@flyc.kernel(known_block_size=[512, 1, 1])
def dsv41_mono_k1_gfx938(
    res: fx.Int64,
    pending: fx.Int64,
    prev: fx.Int64,
    post: fx.Int64,
    comb: fx.Int64,
    fn: fx.Int64,
    hscale: fx.Int64,
    hbase: fx.Int64,
    norm: fx.Int64,
    a: fx.Int64,
    a_scale: fx.Int64,
    b: fx.Int64,
    b_scale: fx.Int64,
    qnorm: fx.Int64,
    knorm: fx.Int64,
    freq: fx.Int64,
    pos: fx.Int64,
    slot_ptr: fx.Int64,
    cache: fx.Int64,
    new_res: fx.Int64,
    coeff: fx.Int64,
    normalized: fx.Int64,
    qr: fx.Int64,
    q: fx.Int64,
    scratch: fx.Int64,
    page_size: fx.Int32,
    page_stride: fx.Int64,
    fold: fx.Constexpr[bool],
    sw_idx: fx.Int64,
    sw_len: fx.Int64,
    top_idx: fx.Int64,
    top_len: fx.Int64,
    keys: fx.Int64,
    lengths: fx.Int64,
    prepare_keys: fx.Constexpr[bool],
    rows: fx.Int32,
    sw_stride: fx.Int32,
    top_stride: fx.Int32,
    iq_ptrs: fx.Int64,
    fuse_iq: fx.Constexpr[bool],
):
    tid = fx.thread_idx.x
    lane, wave = tid % 64, tid // 64
    # Each workgroup owns a request. Model weights and the paged KV pool are shared.
    row_offset = fx.Int64(fx.block_idx.x)
    res = res + row_offset * 40960
    pending = pending + row_offset * 10240
    prev = prev + row_offset * 16
    post = post + row_offset * 16
    comb = comb + row_offset * 64
    new_res = new_res + row_offset * 40960
    normalized = normalized + row_offset * 10240
    qr = qr + row_offset * 2560
    q = q + row_offset * 8192
    scratch = scratch + row_offset * SCRATCH_BYTES
    pos = pos + row_offset * 8
    slot_ptr = slot_ptr + row_offset * 4
    sw_idx = sw_idx + row_offset * sw_stride * 4
    top_idx = top_idx + row_offset * top_stride * 4
    sw_len = sw_len + row_offset * 4
    top_len = top_len + row_offset * 4
    keys = keys + row_offset * 640 * 4
    lengths = lengths + row_offset * 4
    partial = scratch
    collapsed = scratch + 128
    xq = collapsed + 10240
    qkv = xq + 5120
    xs = qkv + 3584
    _seam(
        res,
        pending,
        prev,
        post,
        comb,
        new_res,
        collapsed,
        fn,
        hscale,
        hbase,
        coeff,
        rows,
        partial,
        tid,
        fold,
    )
    _norm_quant(collapsed, norm, normalized, xq, xs, 5120, tid, partial)
    for tile in range(224):
        row = tile * 8 + wave
        dot = _row_dot(xq, a, row, 5120, lane)
        if lane == 0:
            store(qkv, row, dot * (f32(xs, 0) * f32(a_scale, row)), fx.BFloat16)
    fx.gpu.barrier()
    _norm_quant(qkv, qnorm, qr, xq, xs, 1280, tid, partial)
    for tile in range(512):
        row = tile * 8 + wave
        dot = _row_dot(xq, b, row, 1280, lane)
        if lane == 0:
            store(q, row, dot * (f32(xs, 0) * f32(b_scale, row)), fx.BFloat16)
    fx.gpu.barrier()
    # The Flash checkpoint applies Q RoPE directly to the BF16 projection.
    pos_id = load(pos, 0, fx.Int64)
    freq_row = freq + pos_id * 256
    dim = tid % 64
    qcol = wave * 512 + 448 + dim
    val = bf(q, qcol)
    mate = val.shuffle_xor(1, 64)
    sin = f32(freq_row, dim | 1)
    cos = f32(freq_row, dim & ~1)
    sine_term = fx.Float32((dim % 2 == 0).select(-mate * sin, mate * sin))
    store(q, qcol, val * cos + sine_term, fx.BFloat16)
    kv = bf(qkv, 1280 + tid)
    sq = wave_sum(kv * kv)
    if lane == 0:
        store(partial, wave, sq, fx.Float32)
    fx.gpu.barrier()
    sq = f32(partial, lane % 8)
    for delta in (4, 2, 1):
        sq = sq + sq.shuffle_xor(delta, 64)
    kv = kv * rms(sq, 512) * bf(knorm, tid)
    slot = load(slot_ptr, 0, fx.Int32)
    if slot >= 0:
        page = cache + fx.Int64(slot // page_size) * page_stride
        row = slot % page_size
        payload = page + fx.Int64(row * 576)
        if wave < 7:
            peak = wave_max(kv.maximumf(-kv)).maximumf(fx.Float32(1e-4))
            bits = fx.Int32(llvm.bitcast(T.i32, (peak / fx.Float32(448)).ir_value()))
            code = (bits >> 23) + fx.Int32(
                ((bits & 0x7FFFFF) != 0).select(fx.Int32(1), fx.Int32(0))
            )
            inv = fx.Float32(llvm.bitcast(T.f32, ((254 - code) << 23).ir_value()))
            store(payload, tid, pack_f8(kv * inv), fx.Uint8)
            if lane == 0:
                store(page, page_size * 576 + row * 8 + wave, code, fx.Uint8)
        else:
            mate = kv.shuffle_xor(1, 64)
            sine_term = fx.Float32((dim % 2 == 0).select(-mate * sin, mate * sin))
            store(payload + 448, dim, kv * cos + sine_term, fx.BFloat16)

    if fx.const_expr(fuse_iq):
        _index_query(iq_ptrs, xq, xs, normalized, freq_row, scratch + 32768, tid)

    if fx.const_expr(prepare_keys):
        build_keys(sw_idx, sw_len, top_idx, top_len, keys, lengths, tid, slot >= 0)


@flyc.jit
def launch_k1(
    res: fx.Int64,
    pending: fx.Int64,
    prev: fx.Int64,
    post: fx.Int64,
    comb: fx.Int64,
    fn: fx.Int64,
    hscale: fx.Int64,
    hbase: fx.Int64,
    norm: fx.Int64,
    a: fx.Int64,
    a_scale: fx.Int64,
    b: fx.Int64,
    b_scale: fx.Int64,
    qnorm: fx.Int64,
    knorm: fx.Int64,
    freq: fx.Int64,
    pos: fx.Int64,
    slot_ptr: fx.Int64,
    cache: fx.Int64,
    new_res: fx.Int64,
    coeff: fx.Int64,
    normalized: fx.Int64,
    qr: fx.Int64,
    q: fx.Int64,
    scratch: fx.Int64,
    page_size: fx.Int32,
    page_stride: fx.Int64,
    fold: fx.Constexpr[bool],
    sw_idx: fx.Int64,
    sw_len: fx.Int64,
    top_idx: fx.Int64,
    top_len: fx.Int64,
    keys: fx.Int64,
    lengths: fx.Int64,
    prepare_keys: fx.Constexpr[bool],
    stream: fx.Stream,
    rows: fx.Int32 = 1,
    sw_stride: fx.Int32 = 0,
    top_stride: fx.Int32 = 0,
    iq_ptrs: fx.Int64 = 0,
    fuse_iq: fx.Constexpr[bool] = False,
):
    dsv41_mono_k1_gfx938(
        res,
        pending,
        prev,
        post,
        comb,
        fn,
        hscale,
        hbase,
        norm,
        a,
        a_scale,
        b,
        b_scale,
        qnorm,
        knorm,
        freq,
        pos,
        slot_ptr,
        cache,
        new_res,
        coeff,
        normalized,
        qr,
        q,
        scratch,
        page_size,
        page_stride,
        fold,
        sw_idx,
        sw_len,
        top_idx,
        top_len,
        keys,
        lengths,
        prepare_keys,
        rows,
        sw_stride,
        top_stride,
        iq_ptrs,
        fuse_iq,
    ).launch(grid=(rows, 1, 1), block=(512, 1, 1), stream=stream)
