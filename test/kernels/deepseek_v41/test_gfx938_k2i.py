# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


@pytest.mark.parametrize("block_size", [8, 64])
def test_fp4_index_scores(block_size):
    if not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).startswith("gfx938"):
        pytest.skip("requires gfx938")
    from sgl_amd_mono.deepseek_v41.gfx938.k2i import scores

    dev = "cuda"
    rng = torch.Generator(device=dev).manual_seed(438)
    query = torch.randint(256, (32, 64), dtype=torch.uint8, generator=rng, device=dev)
    key = torch.randint(256, (4, 64, 64), dtype=torch.uint8, generator=rng, device=dev)
    qe = torch.randint(121, 133, (32, 4), dtype=torch.uint8, generator=rng, device=dev)
    ke = torch.randint(
        121, 133, (4, 64, 4), dtype=torch.uint8, generator=rng, device=dev
    )
    weights = torch.randn(1, 32, generator=rng, device=dev)
    # DAS allows padding between physical pages.
    cache = torch.empty(4, 4608, dtype=torch.uint8, device=dev)[:, :4352]
    cache[:, :4096] = key.flatten(1)
    cache[:, 4096:] = ke.flatten(1)
    table = torch.tensor([[3, 0, 2]], dtype=torch.int32, device=dev)
    length = 2 * block_size + 3
    lens = torch.tensor([length], dtype=torch.int32, device=dev)
    out = scores(
        (query.unsqueeze(0), qe.view(torch.int32)),
        cache,
        weights,
        lens,
        table,
        length + 1,
        block_size,
    )
    col = torch.arange(length, device=dev)
    slot = table[0, col // block_size] * block_size + col % block_size

    def unpack(packed, exp):
        lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=dev)
        code = torch.stack((packed & 15, packed >> 4), -1).flatten(-2).long()
        return (
            lut[code & 7]
            * (1 - 2 * (code >> 3))
            * torch.exp2(exp.float() - 127).repeat_interleave(32, -1)
        )

    dots = (
        unpack(query, qe).double()
        @ unpack(key.flatten(0, 1)[slot], ke.flatten(0, 1)[slot]).double().T
    )
    ref = (weights.double() @ dots.relu()).float()
    assert (out[:, :length] - ref).abs().max() <= 1e-5 * ref.abs().max()
