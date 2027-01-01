# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""The torch backend of Macenko on CUDA normalizes the tiles of a batch together.

The result is that of one tile at a time, within one uint8 level.
"""

from __future__ import annotations

import pytest
import torch

from stainx import Macenko
from stainx.backends.torch_backend import MacenkoTorch
from tests.torch_interface.test_correctness_against_references import _synthetic_he_tile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")


@pytest.fixture
def normalizer():
    return Macenko(device="cuda", backend="torch").fit(_synthetic_he_tile(64, 64, seed=42).cuda())


def _mixed_batch() -> torch.Tensor:
    """64 x 64 tiles of tissue, and tiles that need special handling."""
    g = torch.Generator().manual_seed(0)
    background = (240 + 2 * torch.randn(1, 3, 64, 64, generator=g)).round().clamp(0, 255).to(torch.uint8)
    no_red_stain = torch.randint(40, 200, (1, 3, 64, 64), dtype=torch.uint8, generator=g)
    no_red_stain[:, 0] = 255  # no pixel has the minimum optical density in all channels
    two_colours = torch.tensor([150, 60, 140], dtype=torch.uint8).reshape(1, 3, 1, 1).repeat(1, 1, 64, 64)
    two_colours[..., 32:] = torch.tensor([235, 150, 180], dtype=torch.uint8).reshape(3, 1, 1)
    constant = torch.full((1, 3, 64, 64), 100, dtype=torch.uint8)
    return torch.cat([_synthetic_he_tile(64, 64, seed=1), background, no_red_stain, two_colours, constant, _synthetic_he_tile(64, 64, seed=2, he_scale=1.3)])


def _nearly_one_colour() -> torch.Tensor:
    """A float tile of three colours less than a uint8 level apart, so the two stain vectors are nearly parallel."""
    colour = torch.tensor([150.0, 60.0, 140.0]).reshape(1, 3, 1, 1) / 255.0
    tile = colour.repeat(1, 1, 64, 64)
    tile[..., 32:] += 0.001 * (torch.tensor([90.0, 40.0, 170.0]).reshape(3, 1, 1) / 255.0 - colour[0])
    tile[:, 1, 0, 0] += 0.0001  # With only two colours the tile would be returned unchanged.
    return tile


def _one_at_a_time(_self, od, *_):
    """Stands in for ``MacenkoTorch._process_batch_torch``, so that every tile is processed on its own."""
    return torch.zeros_like(od), list(range(len(od)))


@pytest.fixture
def single_tile_calls(monkeypatch):
    """One entry for each tile that is processed on its own."""
    calls = []
    one_tile = MacenkoTorch._process_single_image_torch
    monkeypatch.setattr(MacenkoTorch, "_process_single_image_torch", lambda self, *args: calls.append(1) or one_tile(self, *args))
    return calls


@pytest.mark.parametrize("pixels_per_chunk", [2**21, 2 * 64 * 64], ids=["one-chunk", "chunks-of-2"])
def test_batch_matches_one_tile_at_a_time(normalizer, monkeypatch, pixels_per_chunk):
    batch = _mixed_batch().cuda()
    monkeypatch.setattr(MacenkoTorch, "_PIXELS_PER_CHUNK", pixels_per_chunk)
    output = normalizer.transform(batch)
    monkeypatch.setattr(MacenkoTorch, "_process_batch_torch", _one_at_a_time)

    torch.testing.assert_close(output, normalizer.transform(batch), rtol=0, atol=1)


def test_tissue_tiles_are_processed_together(normalizer, single_tile_calls):
    normalizer.transform(torch.cat([_synthetic_he_tile(64, 64, seed=seed) for seed in range(4)]).cuda())

    assert not single_tile_calls


def test_tile_with_nearly_parallel_stain_vectors_is_processed_on_its_own(normalizer, single_tile_calls):
    # Its result depends on rounding noise, so two calls are not compared.
    normalizer.transform(_nearly_one_colour().cuda())

    assert len(single_tile_calls) == 1


def test_blank_tile_with_other_torch_defaults(normalizer):
    batch = _mixed_batch()[:2].cuda()  # tissue and background
    expected = normalizer.transform(batch)
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with torch.device("cuda"):
            output = normalizer.transform(batch)
    finally:
        torch.set_default_dtype(default_dtype)

    torch.testing.assert_close(output, expected, rtol=0, atol=1)


def test_with_gradients_each_tile_is_processed_on_its_own(normalizer, monkeypatch):
    monkeypatch.setattr(MacenkoTorch, "_process_batch_torch", None)  # must not be called
    batch = (_mixed_batch()[[0, 2]].cuda() / 255.0).requires_grad_()

    normalizer.transform(batch).sum().backward()

    assert batch.grad.isfinite().all()
