# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""Macenko.fit works when the default dtype is float64 (issue #89)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from stainx import Macenko
from stainx.backends.torch_cuda_backend import CUDA_AVAILABLE as TORCH_CUDA_AVAILABLE

TARGET = Path(__file__).resolve().parents[1] / "examples" / "data" / "target.png"

no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
no_extension = pytest.mark.skipif(not (torch.cuda.is_available() and TORCH_CUDA_AVAILABLE), reason="torch_cuda extension unavailable")


def _reference(device: str) -> torch.Tensor:
    image = torch.from_numpy(np.array(Image.open(TARGET).convert("RGB"))).permute(2, 0, 1)[None]
    return image.to(device)


@pytest.fixture
def float64_default():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize(("device", "backend"), [pytest.param("cpu", "torch", id="torch-cpu"), pytest.param("cuda", "torch", marks=no_cuda, id="torch-cuda"), pytest.param("cuda", "torch_cuda", marks=no_extension, id="torch_cuda")])
def test_macenko_fit_with_float64_default_dtype(device, backend):
    reference = _reference(device)
    fitted = Macenko(device=device, backend=backend).fit(reference)
    result = fitted.transform(reference)
    assert result.shape == reference.shape

    torch.set_default_dtype(torch.float32)
    baseline = Macenko(device=device, backend=backend).fit(reference).transform(reference)
    # Macenko is not bit-reproducible between identical calls on Linux x86_64 (issue #78).
    assert (result.cpu().int() - baseline.cpu().int()).abs().max() <= 1
