# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""Macenko with tiles of one or two colours (issue #90)."""

from __future__ import annotations

import pytest
import torch

from stainx import Macenko
from tests.torch_interface.test_correctness_against_references import _synthetic_he_tile


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"))])
def device(request):
    return request.param


def _two_colours(right_red: int = 235) -> torch.Tensor:
    tile = torch.tensor([150, 60, 140], dtype=torch.uint8).reshape(1, 3, 1, 1).repeat(1, 1, 64, 64)
    tile[..., 32:] = torch.tensor([right_red, 150, 180]).reshape(3, 1, 1)
    return tile


@pytest.mark.parametrize("tile", [torch.zeros(1, 3, 64, 64), _two_colours(), _two_colours(190)], ids=["black", "one-colour-above-beta", "both-above-beta"])
def test_low_colour_gradient(device, tile):
    normalizer = Macenko(device=device, backend="torch").fit(_synthetic_he_tile(64, 64, seed=42).to(device))
    x = (tile.to(device) / 255.0).requires_grad_()
    output = normalizer.transform(x)
    output.sum().backward()

    # Macenko returns float input on a [0, 255] scale by default.
    torch.testing.assert_close(x.grad, torch.full_like(x, 255.0))
    torch.testing.assert_close(output, x * 255.0)


def test_two_colours_in_uint8_batch(device):
    normalizer = Macenko(device=device, backend="torch").fit(_synthetic_he_tile(64, 64, seed=42).to(device))
    # The tile has three colours even though each channel takes only two values.
    tissue = _two_colours(190).to(device)
    tissue[:, 1, :32, :32] = 150
    batch = torch.cat([_two_colours().to(device), tissue])
    output = normalizer.transform(batch)

    assert torch.equal(output[0], batch[0])
    torch.testing.assert_close(output[1:], normalizer.transform(tissue), rtol=0, atol=1)
    assert not torch.equal(output[1:], tissue)
