# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""The gradient of Reinhard (torch backend) with respect to a float input is finite."""

from __future__ import annotations

import pytest
import torch

from stainx import Reinhard


def _devices():
    yield "cpu"
    yield pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available"))
    yield pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"))


# Each case reaches a pow in the colour conversions that must not spoil the gradient: matching
# random colours leaves the RGB gamut, black has XYZ = 0, and below -0.055 the sRGB gamma base
# is negative.
@pytest.mark.parametrize("pixel", [None, 0.0, -0.2], ids=["random", "black-pixel", "negative-pixel"])
@pytest.mark.parametrize("device", list(_devices()))
def test_input_gradient_is_finite(device, pixel):
    g = torch.Generator().manual_seed(0)
    reference = (torch.rand(1, 3, 64, 64, generator=g) * 255).round().to(torch.uint8)
    source = torch.rand(1, 3, 64, 64, generator=g)
    if pixel is not None:
        source[0, :, 0, 0] = pixel
    source = source.to(device).requires_grad_()
    normalizer = Reinhard(device=device, backend="torch").fit(reference.to(device))

    output = normalizer.transform(source)
    output.sum().backward()

    assert torch.isfinite(source.grad).all()
    assert source.grad.any()
    assert torch.equal(output, normalizer.transform(source.detach())), "recording a gradient must not change the output"
