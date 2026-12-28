# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""The output of Reinhard and histogram matching for an image does not depend on the other images in its batch."""

from __future__ import annotations

import pytest
import torch

from stainx import HistogramMatching, Reinhard
from stainx.backends.torch_cuda_backend import CUDA_AVAILABLE as TORCH_CUDA_AVAILABLE


def _params():
    no_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
    no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
    no_extension = pytest.mark.skipif(not (torch.cuda.is_available() and TORCH_CUDA_AVAILABLE), reason="torch_cuda extension unavailable")
    for cls in (Reinhard, HistogramMatching):
        name = cls.__name__
        yield pytest.param(cls, "torch", "cpu", id=f"{name}-torch-cpu")
        yield pytest.param(cls, "torch", "mps", marks=no_mps, id=f"{name}-torch-mps")
        yield pytest.param(cls, "torch", "cuda", marks=no_cuda, id=f"{name}-torch-cuda")
        yield pytest.param(cls, "torch_cuda", "cuda", marks=no_extension, id=f"{name}-torch_cuda")


def _tiles(dtype: torch.dtype) -> torch.Tensor:
    """Noise tiles with different brightness and contrast, so that no two have the same statistics."""
    g = torch.Generator().manual_seed(0)
    low = torch.tensor([0.0, 0.4, 0.2, 0.5]).view(4, 1, 1, 1)
    high = torch.tensor([0.5, 1.0, 0.6, 0.9]).view(4, 1, 1, 1)
    tiles = low + torch.rand(4, 3, 96, 96, generator=g) * (high - low)
    return (tiles * 255).round().to(torch.uint8) if dtype == torch.uint8 else tiles


def _fitted(cls, backend: str, device: str, dtype: torch.dtype):
    reference = torch.rand(1, 3, 96, 96, generator=torch.Generator().manual_seed(1))
    if dtype == torch.uint8:
        reference = (reference * 255).round().to(torch.uint8)
    return cls(device=device, backend=backend).fit(reference.to(device))


def _assert_same(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # A batched reduction can round differently from a single one: at most one uint8 level.
    atol = 1.0 if expected.dtype == torch.uint8 else 1e-5
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize(("cls", "backend", "device"), list(_params()))
def test_batched_output_matches_one_image_at_a_time(cls, backend, device, dtype):
    normalizer = _fitted(cls, backend, device, dtype)
    tiles = _tiles(dtype).to(device)
    alone = torch.cat([normalizer.transform(tiles[i : i + 1]).cpu() for i in range(len(tiles))])
    _assert_same(normalizer.transform(tiles).cpu(), alone)


@pytest.mark.parametrize(("cls", "backend", "device"), list(_params()))
def test_nan_in_one_image_leaves_the_others_unchanged(cls, backend, device):
    normalizer = _fitted(cls, backend, device, torch.float32)
    tiles = _tiles(torch.float32)
    clean = normalizer.transform(tiles.to(device)).cpu()
    tiles[0, 0, 0, 0] = float("nan")
    _assert_same(normalizer.transform(tiles.to(device)).cpu()[1:], clean[1:])
