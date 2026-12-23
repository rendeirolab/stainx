# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""Macenko with negative and non-finite float input.

Negative values are clamped to 0. Pixels with NaN or +inf are left out of the fit
and of the statistics of each image, and stay NaN in the output.
"""

from __future__ import annotations

import pytest
import torch

from stainx import Macenko
from stainx.backends.torch_cuda_backend import CUDA_AVAILABLE as TORCH_CUDA_AVAILABLE
from tests.torch_interface.test_correctness_against_references import _synthetic_he_tile

# Output is ~[0, 255]; the solves are not bit-reproducible on every BLAS.
ATOL = 1e-2


def _config_params():
    no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
    no_extension = pytest.mark.skipif(not (torch.cuda.is_available() and TORCH_CUDA_AVAILABLE), reason="torch_cuda extension unavailable")
    yield pytest.param(("cpu", "torch", "stable"), id="cpu")
    yield pytest.param(("mps", "torch", "stable"), id="mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available"))
    yield pytest.param(("cuda", "torch", "stable"), id="cuda", marks=no_cuda)
    yield pytest.param(("cuda", "torch_cuda", "stable"), id="torch_cuda-stable", marks=no_extension)
    yield pytest.param(("cuda", "torch_cuda", "fast"), id="torch_cuda-fast", marks=no_extension)


@pytest.fixture(params=list(_config_params()))
def config(request):
    return request.param


def _macenko(config, reference: torch.Tensor) -> Macenko:
    device, backend, precision = config
    return Macenko(device=device, backend=backend, precision=precision).fit(reference.to(device))


def _he_float(seed: int) -> torch.Tensor:
    return _synthetic_he_tile(64, 64, seed=seed).float() / 255.0


def _finite_pixels(image: torch.Tensor) -> torch.Tensor:
    """The finite pixels of a (3, H, W) image as a (1, 3, K, 1) image."""
    return image[:, torch.isfinite(image).all(dim=0)].reshape(1, 3, -1, 1)


def _with_negative_values(images: torch.Tensor) -> torch.Tensor:
    images = images.clone()
    images[0, :, 3, 4] = -1.0 / 255.0  # log(0)
    images[0, 1, 5, 6] = -1.0  # log of a negative number
    return images


def _with_non_finite_values(images: torch.Tensor, value: float) -> torch.Tensor:
    images = images.clone()
    images[0, :, 3, 4] = value  # all channels
    images[0, 1, 5, 6] = value  # one channel
    return images


def test_negative_values_are_clamped_to_zero(config):
    device = config[0]
    reference = _with_negative_values(_he_float(seed=42))
    source = _with_negative_values(_he_float(seed=123)).to(device)

    normalizer = _macenko(config, reference)
    clamped = _macenko(config, reference.clamp(min=0))
    result = normalizer.transform(source)

    assert torch.allclose(normalizer._stain_matrix, clamped._stain_matrix, rtol=0, atol=1e-5)
    assert torch.allclose(normalizer._target_max_conc, clamped._target_max_conc, rtol=1e-4, atol=0)
    assert torch.isfinite(result).all()
    assert torch.allclose(result, normalizer.transform(source.clamp(min=0)), rtol=0, atol=ATOL)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_pixels_are_left_out(config, value):
    device = config[0]
    reference = _with_non_finite_values(_he_float(seed=42), value)
    source = _with_non_finite_values(torch.cat([_he_float(seed=123), _he_float(seed=7)]), value).to(device)

    normalizer = _macenko(config, reference)
    finite_only = _macenko(config, _finite_pixels(reference[0]))
    result = normalizer.transform(source)

    assert torch.allclose(normalizer._stain_matrix, finite_only._stain_matrix, rtol=0, atol=1e-5)
    assert torch.allclose(normalizer._target_max_conc, finite_only._target_max_conc, rtol=1e-4, atol=0)
    # NaN exactly at the invalid pixels, the rest as if those pixels did not exist.
    finite = torch.isfinite(source).all(dim=1, keepdim=True)
    assert torch.equal(torch.isnan(result), ~finite.expand_as(result))
    for image, output in zip(source, result, strict=True):
        expected = normalizer.transform(_finite_pixels(image)).reshape(3, -1)
        assert torch.allclose(output[:, torch.isfinite(image).all(dim=0)], expected, rtol=0, atol=ATOL)


def test_noise_with_negative_values_gives_finite_output(config):
    g = torch.Generator().manual_seed(0)
    reference = torch.randn(1, 3, 64, 64, generator=g)
    source = torch.randn(2, 3, 64, 64, generator=g)

    result = _macenko(config, reference).transform(source.to(config[0]))

    assert torch.isfinite(result).all()


@pytest.mark.parametrize("finite_pixels", [0, 2])
def test_too_few_finite_pixels_raises(config, finite_pixels):
    reference = _he_float(seed=42)
    images = torch.full((1, 3, 8, 8), float("nan"))
    images[0, :, 0, :finite_pixels] = 0.5

    with pytest.raises(ValueError, match="at least 3 finite pixels"):
        _macenko(config, images)
    with pytest.raises(ValueError, match="at least 3 finite pixels"):
        _macenko(config, reference).transform(images.to(config[0]))
