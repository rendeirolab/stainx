# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""``transform`` keeps the shape and dtype of its input and returns a contiguous tensor on the normalizer's device."""

from __future__ import annotations

import pytest
import torch

from stainx import HistogramMatching, Macenko, Reinhard
from stainx.backends.torch_cuda_backend import CUDA_AVAILABLE as TORCH_CUDA_AVAILABLE

DTYPES = [torch.uint8, torch.float16, torch.bfloat16, torch.float32, torch.float64]


def _params():
    no_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")
    no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
    no_extension = pytest.mark.skipif(not (torch.cuda.is_available() and TORCH_CUDA_AVAILABLE), reason="torch_cuda extension unavailable")
    for cls, kwargs, name in ((Reinhard, {}, "Reinhard"), (HistogramMatching, {}, "HistogramMatching"), (HistogramMatching, {"channel_axis": -1}, "HistogramMatching-NHWC"), (Macenko, {}, "Macenko")):
        yield pytest.param(cls, kwargs, "torch", "cpu", id=f"{name}-torch-cpu")
        yield pytest.param(cls, kwargs, "torch", "mps", marks=no_mps, id=f"{name}-torch-mps")
        yield pytest.param(cls, kwargs, "torch", "cuda", marks=no_cuda, id=f"{name}-torch-cuda")
        yield pytest.param(cls, kwargs, "torch_cuda", "cuda", marks=no_extension, id=f"{name}-torch_cuda")
    yield pytest.param(Macenko, {"precision": "fast"}, "torch_cuda", "cuda", marks=no_extension, id="Macenko-torch_cuda-fast")


@pytest.mark.parametrize(("cls", "kwargs", "backend", "device"), list(_params()))
def test_output_dtype_layout_and_device(cls, kwargs, backend, device):
    generator = torch.Generator().manual_seed(0)
    reference, source = (torch.rand(n, 3, 64, 64, generator=generator) for n in (1, 2))
    if kwargs.get("channel_axis") == -1:
        reference, source = (x.permute(0, 2, 3, 1).contiguous() for x in (reference, source))
    normalizer = cls(device=device, backend=backend, **kwargs).fit((reference * 255).round().to(torch.uint8))

    for dtype in DTYPES:
        if device == "mps" and dtype == torch.float64:
            continue  # MPS has no float64
        images = (source * 255).round().to(dtype) if dtype == torch.uint8 else source.to(dtype)
        # The input is on the CPU: the output is on the normalizer's device all the same.
        output = normalizer.transform(images)
        assert output.dtype == dtype
        assert output.shape == images.shape
        assert output.is_contiguous(), f"{dtype}: strides {output.stride()}"
        assert output.device.type == device
