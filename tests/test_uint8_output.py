# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""Reinhard and Macenko round ``uint8`` output to the nearest level, so it has no offset from float output."""

from __future__ import annotations

import pytest
import torch

from stainx import Macenko, Reinhard
from stainx.backends.torch_cuda_backend import CUDA_AVAILABLE as TORCH_CUDA_AVAILABLE
from tests.torch_interface.test_correctness_against_references import _synthetic_he_tile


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


@pytest.mark.parametrize(("cls", "backend", "device", "kwargs"), list(_params()))
def test_uint8_output_is_the_rounded_float_output(cls, backend, device, kwargs):
    reference = _synthetic_he_tile(128, 128, seed=42).to(device)
    source = _synthetic_he_tile(128, 128, seed=123, he_scale=1.15).to(device)
    normalizer = cls(device=device, backend=backend, **kwargs).fit(reference)

    from_uint8 = normalizer.transform(source)
    # The same pixels as float in [0, 1]. Reinhard returns [0, 1] for them and Macenko [0, 255].
    from_float = normalizer.transform(source.float() / 255.0) * (255.0 if cls is Reinhard else 1.0)

    assert from_uint8.dtype == torch.uint8
    difference = from_uint8.float() - from_float.clamp(0, 255)
    # Rounding moves a value by half a level at most. The margin is for float noise between the two calls.
    assert difference.abs().max().item() <= 0.75
    assert abs(difference.mean().item()) < 0.05
