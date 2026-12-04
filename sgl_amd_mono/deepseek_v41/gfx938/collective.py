# SPDX-License-Identifier: Apache-2.0
"""The two K2 reductions use separate uncached peer-buffer regions.

Each rank publishes its BF16 partial, waits for all producers, and sums in
rank order. Reaching the other collective before reusing a region ensures
that every reader has finished with its previous generation.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T

from .device import bf, load, ptr, store

# Align the generation number to its own cache line after each 5120-wide row.
REGION = 5120 * 2 + 128
NBYTES = 2 * REGION


def _ready(addr):
    return fx.Int64(
        llvm.load(
            T.i64,
            ptr(addr, 10240),
            alignment=8,
            volatile_=True,
            ordering=llvm.AtomicOrdering.acquire,
        )
    )


@flyc.jit
def reduce_partial(partial, addresses, rank, tp, phase, generation, tid):
    offset = fx.Int64(fx.block_idx.x) * NBYTES + phase * REGION
    local = load(addresses, rank, fx.Int64) + offset
    for tile in range(10):
        i = tile * 512 + tid
        store(local, i, bf(partial, i), fx.BFloat16)
    llvm.fence(llvm.AtomicOrdering.release)
    fx.gpu.barrier()
    if tid == 0:
        llvm.store(
            generation.ir_value(),
            ptr(local, 10240),
            alignment=8,
            ordering=llvm.AtomicOrdering.release,
        )
    # All 512 lanes acquire the publications before loading peer data.
    for src in fx.range_constexpr(tp):
        remote = load(addresses, src, fx.Int64) + offset
        seen = _ready(remote)
        if seen != generation:
            start = fx.Int64(
                llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
            )
            while seen != generation:
                seen = _ready(remote)
                if fx.Int64(
                    llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
                ) - start > fx.Int64(30000000000):
                    llvm.intr_trap()
    for tile in range(10):
        i = tile * 512 + tid
        value = fx.Float32(0)
        for src in fx.range_constexpr(tp):
            value = value + bf(load(addresses, src, fx.Int64) + offset, i)
        store(partial, i, value, fx.BFloat16)
    fx.gpu.barrier()
