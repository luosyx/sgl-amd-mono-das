# SPDX-License-Identifier: Apache-2.0
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist

from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.deepseek_v41.gfx938.collective import NBYTES, reduce_partial


@flyc.kernel(known_block_size=[512, 1, 1])
def peers(
    a: fx.Int64,
    b: fx.Int64,
    addresses: fx.Int64,
    rank: fx.Int32,
    size: fx.Constexpr[int],
    epoch: fx.Int64,
):
    reduce_partial(a, addresses, rank, size, 0, epoch, fx.thread_idx.x)
    reduce_partial(b, addresses, rank, size, 1, epoch, fx.thread_idx.x)


@flyc.jit
def dispatch(
    a: fx.Int64,
    b: fx.Int64,
    addresses: fx.Int64,
    rank: fx.Int32,
    size: fx.Constexpr[int],
    epoch: fx.Int64,
    stream: fx.Stream,
):
    peers(a, b, addresses, rank, size, epoch).launch(
        grid=(1, 1, 1), block=(512, 1, 1), stream=stream
    )


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    size = dist.get_world_size()
    peer = PeerBuffer(NBYTES, dist.group.WORLD, rank, size, torch.device("cuda", rank))
    for gen in range(1, 9):
        a = torch.full((5120,), float(rank + gen), dtype=torch.bfloat16, device="cuda")
        b = torch.full_like(a, 3.0 * rank - gen)
        dispatch(
            a.data_ptr(),
            b.data_ptr(),
            peer.addresses.data_ptr(),
            rank,
            size,
            gen,
            torch.cuda.current_stream(),
        )
        torch.cuda.synchronize()
        assert torch.all(a == size * gen + size * (size - 1) // 2), a[:2]
        assert torch.all(b == 3 * size * (size - 1) // 2 - size * gen), b[:2]
    print(rank, "two in-kernel peer reductions passed 8 generations", flush=True)
    dist.barrier()
    peer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
