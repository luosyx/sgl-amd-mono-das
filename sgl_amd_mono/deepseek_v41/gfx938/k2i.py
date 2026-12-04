# SPDX-License-Identifier: Apache-2.0
"""The K2i scoring launch between K1 and K2, on the DAS fused FP4 index pages.

Each wave scores one logical key. Each lane reads the same two channel
positions of Q and K and reduces the head dot product across the wave.
Candidate selection stays with the caller, as in gfx950/indexer/k2i.py.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T


def _ptr(base, byte_offset):
    return llvm.inttoptr(
        ir.Type.parse("!llvm.ptr<1>"), (base + fx.Int64(byte_offset)).ir_value()
    )


def _i32(base, index):
    return fx.Int32(llvm.load(T.i32, _ptr(base, fx.Int64(index) * 4), alignment=4))


def _byte(base, index):
    return fx.Int32(fx.Uint8(llvm.load(T.i8, _ptr(base, index), alignment=1))) & 255


def _e2m1(code):
    # Magnitudes in half units: 0, 1, 2, 3, 4, 6, 8, 12.
    mag = code & 7
    twice = (mag < 5).select(
        mag, (mag == 5).select(6, (mag == 6).select(fx.Int32(8), fx.Int32(12)))
    )
    return fx.Float32(fx.Int32(((code & 8) != 0).select(-twice, twice))) * 0.5


@flyc.kernel
def dsv41_mono_k2i_gfx938(
    query: fx.Int64,
    scales: fx.Int64,
    cache: fx.Int64,
    weights: fx.Int64,
    table: fx.Int64,
    lens: fx.Int64,
    out: fx.Int64,
    table_size: fx.Constexpr[int],
    page_stride: fx.Int64,
    max_len: fx.Int32,
    table_stride: fx.Int32,
):
    row = fx.Int64(fx.block_idx.y)
    query = query + row * 32 * 64
    scales = scales + row * 32 * 4
    weights = weights + row * 32 * 4
    table = table + row * table_stride * 4
    lens = lens + row * 4
    out = out + row * max_len * 4
    lane = fx.thread_idx.x % 64
    col = fx.block_idx.x * 4 + fx.thread_idx.x // 64
    if (col < max_len) & (col < _i32(lens, 0)):
        slot = _i32(table, col // table_size) * table_size + col % table_size
        page = slot // 64
        offset = slot % 64
        group = lane // 16
        packed_k = _byte(
            cache, page_stride * fx.Int64(page) + fx.Int64(offset * 64 + lane)
        )
        k_exp = _byte(
            cache,
            page_stride * fx.Int64(page) + fx.Int64(4096 + offset * 4 + group),
        )
        k_scale = fx.Float32(k_exp - 127).exp2()
        k0 = _e2m1(packed_k & 15) * k_scale
        k1 = _e2m1((packed_k >> 4) & 15) * k_scale
        score = fx.Float32(0)
        for head in range(32):
            packed_q = _byte(query, head * 64 + lane)
            q_exp = (_i32(scales, head) >> (group * 8)) & 255
            q_scale = fx.Float32(q_exp - 127).exp2()
            q0 = _e2m1(packed_q & 15) * q_scale
            q1 = _e2m1((packed_q >> 4) & 15) * q_scale
            dot = q0 * k0 + q1 * k1
            for shift in (32, 16, 8, 4, 2, 1):
                dot = dot + dot.shuffle_xor(shift, 64)
            score = score + dot.maximumf(fx.Float32(0.0)) * fx.Float32(
                llvm.load(T.f32, _ptr(weights, head * 4), alignment=4)
            )
        if lane == 0:
            llvm.store(score.ir_value(), _ptr(out, col * 4), alignment=4)


@flyc.jit
def _launch(
    query: fx.Int64,
    scales: fx.Int64,
    cache: fx.Int64,
    weights: fx.Int64,
    table: fx.Int64,
    lens: fx.Int64,
    out: fx.Int64,
    table_size: fx.Constexpr[int],
    page_stride: fx.Int64,
    max_len: fx.Int32,
    rows: fx.Int32,
    table_stride: fx.Int32,
    stream: fx.Stream,
):
    dsv41_mono_k2i_gfx938(
        query,
        scales,
        cache,
        weights,
        table,
        lens,
        out,
        table_size,
        page_stride,
        max_len,
        table_stride,
    ).launch(grid=((max_len + 3) // 4, rows, 1), block=(256, 1, 1), stream=stream)


def scores(q, cache, weights, context_lens, table, max_len, table_size):
    """Score each decode request up to its device-side context length."""
    query, scales = q
    rows = weights.shape[0]
    if query.shape not in ((rows, 32, 64), (rows, 1, 32, 64)) or query.dtype not in (
        torch.int8,
        torch.uint8,
    ):
        raise ValueError(
            "expected one query per request with 32 FP4 heads and 128 channels"
        )
    if (
        scales.numel() != rows * 32
        or scales.dtype != torch.int32
        or weights.shape != (rows, 32)
        or weights.dtype != torch.float32
    ):
        raise ValueError(
            "expected 32 packed int32 query scales and float32 head weights"
        )
    if (
        table_size not in (8, 64)
        or max_len < 0
        or table.ndim != 2
        or table.shape[0] != rows
        or max_len > table.shape[1] * table_size
        or table.dtype != torch.int32
    ):
        raise ValueError(
            "expected one int32 block-table row per request with 8 or 64 slots per entry"
        )
    if context_lens.numel() != rows or context_lens.dtype != torch.int32:
        raise ValueError("expected one int32 context length per request")
    if (
        any(
            x.device != query.device
            for x in (scales, cache, weights, context_lens, table)
        )
        or not query.is_cuda
    ):
        raise ValueError("all scorer tensors must share an HCU device")
    if cache.dtype != torch.uint8 or tuple(cache.shape[1:]) not in (
        (4352,),
        (64, 1, 68),
    ):
        raise ValueError("expected 64 packed 68-byte index records per page")
    cache = cache.view(cache.shape[0], 4352)
    out = torch.empty((rows, max_len), dtype=torch.float32, device=query.device)
    if max_len:
        with torch.cuda.device(query.device):
            if (
                not all(
                    x.is_contiguous() for x in (query, scales, weights, context_lens)
                )
                or table.stride(1) != 1
                or cache.stride(1) != 1
            ):
                raise ValueError(
                    "expected contiguous index rows and packed page payloads"
                )
            _launch(
                *(
                    x.data_ptr()
                    for x in (query, scales, cache, weights, table, context_lens, out)
                ),
                table_size,
                cache.stride(0),
                max_len,
                rows,
                table.stride(0),
                torch.cuda.current_stream(),
            )
    return out
