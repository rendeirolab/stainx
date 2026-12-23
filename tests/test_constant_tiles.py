# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""Reinhard and Macenko return single-colour tiles unchanged on every backend and device."""

from __future__ import annotations

import pytest
import torch

from stainx import Macenko, Reinhard, StainNormalizerTransform
from stainx.backends.torch_cuda_backend import CUDA_AVAILABLE as TORCH_CUDA_AVAILABLE

# White, black, grey, pink, and 239 (zero optical density at Macenko's Io = 240).
COLOURS = [(255, 255, 255), (0, 0, 0), (128, 128, 128), (230, 170, 200), (239, 239, 239)]


def _params():
    no_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
    no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
    no_extension = pytest.mark.skipif(not (torch.cuda.is_available() and TORCH_CUDA_AVAILABLE), reason="torch_cuda extension unavailable")
    for cls in (Reinhard, Macenko):
        name = cls.__name__
        yield pytest.param(cls, "torch", "cpu", {}, id=f"{name}-torch-cpu")
        yield pytest.param(cls, "torch", "mps", {}, marks=no_mps, id=f"{name}-torch-mps")
        yield pytest.param(cls, "torch", "cuda", {}, marks=no_cuda, id=f"{name}-torch-cuda")
        yield pytest.param(cls, "torch_cuda", "cuda", {}, marks=no_extension, id=f"{name}-torch_cuda")
    yield pytest.param(Macenko, "torch_cuda", "cuda", {"precision": "fast"}, marks=no_extension, id="Macenko-torch_cuda-fast")


def _random_tile(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(1, 3, 128, 128, generator=g) * 255).round().to(torch.uint8)


def _constant_tile(colour: tuple[int, int, int]) -> torch.Tensor:
    return torch.tensor(colour, dtype=torch.uint8).view(1, 3, 1, 1).repeat(1, 1, 128, 128)


def _assert_unchanged(cls, output: torch.Tensor, tile: torch.Tensor) -> None:
    if tile.dtype == torch.uint8:
        assert torch.equal(output, tile)
        return
    # Macenko returns float input on a [0, 255] scale unless normalize_to_0_1 is set.
    full_scale = 255.0 if cls is Macenko else 1.0
    torch.testing.assert_close(output, tile * full_scale)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize(("cls", "backend", "device", "kwargs"), list(_params()))
def test_constant_tile_is_returned_unchanged(cls, backend, device, kwargs, dtype):
    normalizer = cls(device=device, backend=backend, **kwargs).fit(_random_tile(0).to(device))
    # One tile per call: Reinhard statistics are degenerate only if the whole batch has one colour.
    for colour in COLOURS:
        tile = _constant_tile(colour)
        if dtype != torch.uint8:
            tile = tile.float() / 255.0
        _assert_unchanged(cls, normalizer.transform(tile.to(device)).cpu(), tile)


@pytest.mark.parametrize(("cls", "backend", "device", "kwargs"), list(_params()))
def test_constant_tiles_in_a_mixed_batch(cls, backend, device, kwargs):
    normalizer = cls(device=device, backend=backend, **kwargs).fit(_random_tile(0).to(device))
    batch = torch.cat([_random_tile(1), _constant_tile((255, 255, 255)), _constant_tile((230, 170, 200))])
    output = normalizer.transform(batch.to(device)).cpu()

    _assert_unchanged(cls, output[1:], batch[1:])
    assert not torch.allclose(output[:1].float(), batch[:1].float(), atol=1.0, rtol=0), "the ordinary tile must still be normalized"


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_non_finite_tile_is_not_passed_through(value):
    normalizer = Reinhard(device="cpu").fit(_random_tile(0))
    output = normalizer.transform(torch.full((1, 3, 32, 32), value))
    assert output.isnan().all(), "a tile of non-finite values must not come out looking valid"


def test_constant_tile_with_normalize_to_0_1():
    transform = StainNormalizerTransform(method="macenko", reference=_random_tile(0), device="cpu")
    tile = _constant_tile((230, 170, 200)).float() / 255.0
    torch.testing.assert_close(transform(tile), tile)
