# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""Macenko with tiles that hold (almost) no stain.

With fewer than 1 % of the pixels stained (optical density of at least 0.15 in
some channel) there is nothing to normalize: ``transform`` returns such a tile
unchanged and ``fit`` raises ``ValueError``.
"""

from __future__ import annotations

import pytest
import torch

from tests.torch_interface.test_correctness_against_references import _synthetic_he_tile
from tests.torch_interface.test_macenko_invalid_pixels import _config_params, _macenko


@pytest.fixture(params=list(_config_params()))
def config(request):
    return request.param


def _near_white_tile(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (240 + 2 * torch.randn(1, 3, 128, 128, generator=g)).round().clamp(0, 255).to(torch.uint8)


def _with_patch(patch_side: int) -> torch.Tensor:
    """Near-white tile with a square of stained tissue in one corner."""
    tile = _near_white_tile()
    tile[:, :, :patch_side, :patch_side] = _synthetic_he_tile(patch_side, patch_side, seed=123)
    return tile


def _pale_pink_tile() -> torch.Tensor:
    """Stained in green everywhere, but no pixel reaches an optical density of 0.15 in red."""
    g = torch.Generator().manual_seed(0)
    return torch.stack([torch.randint(low, low + 12, (64, 64), dtype=torch.uint8, generator=g) for low in (226, 170, 195)])[None]


BLANK_TILES = {"white": torch.full((1, 3, 128, 128), 255, dtype=torch.uint8), "noise": _near_white_tile(), "small-patch": _with_patch(12)}


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize("name", list(BLANK_TILES))
def test_blank_tile_is_returned_unchanged(config, name, dtype):
    tile = BLANK_TILES[name]
    if dtype != torch.uint8:
        tile = tile.float() / 255.0
    output = _macenko(config, _synthetic_he_tile(64, 64, seed=42)).transform(tile.to(config[0])).cpu()

    if dtype == torch.uint8:
        assert torch.equal(output, tile)
    else:
        torch.testing.assert_close(output, tile * 255.0)


def test_blank_tile_does_not_change_the_rest_of_the_batch(config):
    normalizer = _macenko(config, _synthetic_he_tile(64, 64, seed=42))
    tissue = _synthetic_he_tile(128, 128, seed=7)
    batch = torch.cat([BLANK_TILES["noise"], tissue]).to(config[0])

    output = normalizer.transform(batch)

    assert torch.equal(output[:1], batch[:1])
    # The torch_cuda kernels can round a value differently in a larger batch.
    torch.testing.assert_close(output[1:], normalizer.transform(tissue.to(config[0])), rtol=0, atol=1)


@pytest.mark.parametrize("tile", [pytest.param(_with_patch(18), id="2-percent-tissue"), pytest.param(_pale_pink_tile(), id="pale-stain")])
def test_tile_with_some_stain_is_still_normalized(config, tile):
    output = _macenko(config, _synthetic_he_tile(64, 64, seed=42)).transform(tile.to(config[0])).cpu()

    assert not torch.allclose(output.float(), tile.float(), rtol=0, atol=5)


def test_non_finite_pixels_of_a_blank_tile_stay_nan(config):
    tile = _near_white_tile().float() / 255.0
    tile[0, :, 3, 4] = float("nan")
    tile[0, 1, 5, 6] = float("inf")

    output = _macenko(config, _synthetic_he_tile(64, 64, seed=42)).transform(tile.to(config[0])).cpu()

    finite = torch.isfinite(tile).all(dim=1, keepdim=True).expand_as(tile)
    assert torch.equal(torch.isnan(output), ~finite)
    torch.testing.assert_close(output[finite], tile[finite] * 255.0)


@pytest.mark.parametrize("name", list(BLANK_TILES))
def test_fit_on_a_blank_reference_raises(config, name):
    with pytest.raises(ValueError, match="reference without stain"):
        _macenko(config, BLANK_TILES[name])


def test_fit_without_pixels_for_the_stain_plane_raises(config):
    with pytest.raises(ValueError, match="at least 3 pixels"):
        _macenko(config, _pale_pink_tile())
