# SPDX-License-Identifier: Apache-2.0
"""Device helpers for batched gfx938 decode on DTK FlyDSL 0.2."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T

MAX_BATCH = 8
SCRATCH_BYTES = 100000  # per request, shared by its K1 and K2 workgroups


def ptr(base, offset):
    return llvm.inttoptr(
        ir.Type.parse("!llvm.ptr<1>"), (base + fx.Int64(offset)).ir_value()
    )


def load(base, i, dtype):
    return dtype(
        llvm.load(
            dtype.ir_type,
            ptr(base, fx.Int64(i) * (dtype.width // 8)),
            alignment=dtype.width // 8,
        )
    )


def store(base, i, value, dtype):
    llvm.store(
        dtype(value).ir_value(),
        ptr(base, fx.Int64(i) * (dtype.width // 8)),
        alignment=dtype.width // 8,
    )


def bf(base, i):
    return fx.Float32(load(base, i, fx.BFloat16))


def f32(base, i):
    return load(base, i, fx.Float32)


def wave_sum(x):
    for delta in (32, 16, 8, 4, 2, 1):
        x = x + x.shuffle_xor(delta, 64)
    return x


def wave_max(x):
    for delta in (32, 16, 8, 4, 2, 1):
        x = x.maximumf(x.shuffle_xor(delta, 64))
    return x


def rms(total, width):
    return fx.Float32(
        (total / fx.Float32(width) + fx.Float32(1e-20)).ir_value().rsqrt()
    )


def pack_f8(x):
    # DTK e4m3fn saturating round-to-nearest, keep the low byte.
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [x.ir_value()],
            "v_cvt_pk_fp8_f32 $0, $1, $1, $1",
            "=v,v",
            has_side_effects=False,
        )
    )


def unpack_f8(bits):
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [bits.ir_value()],
            "v_cvt_f32_fp8 $0, $1",
            "=v,v",
            has_side_effects=False,
        )
    )


def f8(base, i):
    return unpack_f8(fx.Int32(load(base, i, fx.Uint8)) & 255)


def round_bf(x):
    return fx.Float32(fx.BFloat16(x))


def activation_scales(peak):
    # The DAS channel-wise quantizer computes the two ratios independently.
    # A reciprocal of the rounded output scale changes E4M3 ties.
    limit = fx.Float32(448)
    inv = fx.Float32((peak == 0).select(fx.Float32(0), limit / peak))
    return peak / limit, inv


@flyc.jit
def build_keys(swa, nswa, top, ntop, keys, lengths, tid, live):
    n = fx.Int32(live.select(load(ntop, 0, fx.Int32), fx.Int32(0)))
    m = fx.Int32(live.select(load(nswa, 0, fx.Int32), fx.Int32(0)))
    # The key table holds at most the model's top-512 and the 128-slot window.
    n = fx.Int32((n < 0).select(fx.Int32(0), (n > 512).select(fx.Int32(512), n)))
    m = fx.Int32((m < 0).select(fx.Int32(0), (m > 128).select(fx.Int32(128), m)))
    if tid == 0:
        store(lengths, 0, n + m, fx.Int32)
    for tile in fx.range_constexpr(2):
        i = tid + tile * 512
        if i < n + m:
            if i < n:
                slot = load(top, i, fx.Int32)
                store(keys, i, slot | fx.Int32(-2147483648), fx.Int32)
            else:
                store(keys, i, load(swa, i - n, fx.Int32), fx.Int32)
    fx.gpu.barrier()
