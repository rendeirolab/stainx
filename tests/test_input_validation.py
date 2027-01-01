# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""Every normalizer rejects the same invalid input with the same error on every backend and device."""

from __future__ import annotations

import pytest
import torch

from stainx import HistogramMatching, Macenko, Reinhard
from stainx.backends.torch_cuda_backend import CUDA_AVAILABLE as TORCH_CUDA_AVAILABLE


def _backends():
    no_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
    no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
    no_extension = pytest.mark.skipif(not (torch.cuda.is_available() and TORCH_CUDA_AVAILABLE), reason="torch_cuda extension unavailable")
    yield pytest.param("torch", "cpu", id="torch-cpu")
    yield pytest.param("torch", "mps", marks=no_mps, id="torch-mps")
    yield pytest.param("torch", "cuda", marks=no_cuda, id="torch-cuda")
    yield pytest.param("torch_cuda", "cuda", marks=no_extension, id="torch_cuda")


def _batch(channels: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return (torch.rand(1, channels, 64, 64, generator=g) * 255).round().to(torch.uint8)


@pytest.mark.parametrize("cls", [HistogramMatching, Macenko, Reinhard])
@pytest.mark.parametrize(("backend", "device"), list(_backends()))
def test_invalid_input_is_rejected(cls, backend, device):
    image = _batch()
    normalizer = cls(device=device, backend=backend).fit(image.to(device))
    cases = [(image[:, :1], ValueError, "channels"), (_batch(channels=4), ValueError, "channels"), (image.permute(0, 2, 3, 1), ValueError, "channels"), (image[0], ValueError, "4D"), (image.to(torch.int32), TypeError, "uint8"), (image > 127, TypeError, "uint8")]
    for invalid, error, match in cases:
        with pytest.raises(error, match=match):
            normalizer.transform(invalid.to(device))
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        normalizer.transform(image.numpy())


@pytest.mark.parametrize("cls", [HistogramMatching, Macenko, Reinhard])
@pytest.mark.parametrize(("backend", "device"), list(_backends()))
def test_invalid_reference_is_rejected(cls, backend, device):
    image = _batch()
    normalizer = cls(device=device, backend=backend)
    cases = [(image[0], ValueError, "4D"), (image.to(torch.int32), TypeError, "uint8"), (image[:0], ValueError, "empty")]
    if cls is not HistogramMatching:
        cases += [(image[:, :1], ValueError, "channels"), (image.permute(0, 2, 3, 1), ValueError, "channels")]
    for invalid, error, match in cases:
        with pytest.raises(error, match=match):
            normalizer.fit(invalid.to(device))
    # A rejected reference does not leave the normalizer fitted.
    with pytest.raises(ValueError, match="fit"):
        normalizer.transform(image.to(device))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize("cls", [HistogramMatching, Macenko, Reinhard])
@pytest.mark.parametrize(("backend", "device"), list(_backends()))
def test_empty_batch_gives_empty_batch(cls, backend, device, dtype):
    normalizer = cls(device=device, backend=backend).fit(_batch().to(device))
    empty = torch.empty((0, 3, 32, 32), dtype=dtype, device=device)
    output = normalizer.transform(empty)
    assert (output.shape, output.dtype, output.device.type) == (empty.shape, dtype, device)


@pytest.mark.parametrize("channel_axis", [0, 2, -2, 7])
def test_histogram_matching_rejects_invalid_channel_axis(channel_axis):
    with pytest.raises(ValueError, match="Unsupported channel_axis"):
        HistogramMatching(device="cpu", backend="torch", channel_axis=channel_axis)


@pytest.mark.parametrize("channel_axis", [1, -1])
@pytest.mark.parametrize(("backend", "device"), list(_backends()))
def test_histogram_matching_needs_as_many_channels_as_the_reference(backend, device, channel_axis):
    gray, rgb = _batch(channels=1), _batch()
    if channel_axis == -1:
        gray, rgb = gray.permute(0, 2, 3, 1), rgb.permute(0, 2, 3, 1)
    gray, rgb = gray.to(device), rgb.to(device)
    normalizer = HistogramMatching(device=device, backend=backend, channel_axis=channel_axis).fit(gray)
    assert normalizer.transform(gray).shape == gray.shape
    with pytest.raises(ValueError, match="channels"):
        normalizer.transform(rgb)
    # Fitting again may change the number of channels.
    assert normalizer.fit(rgb).transform(rgb).shape == rgb.shape
