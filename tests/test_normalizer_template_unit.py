# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

import pytest
import torch

from stainx import HistogramMatching, Macenko, Reinhard


def test_transform_requires_fit():
    n = Reinhard(backend="torch", device="cpu")
    x = torch.rand(1, 3, 8, 8)
    with pytest.raises(ValueError, match="fit"):
        _ = n.transform(x)


def test_fit_transform_runs_and_preserves_shape():
    n = Reinhard(backend="torch", device="cpu")
    x = (torch.rand(1, 3, 8, 8) * 255).round().to(torch.uint8)
    y = n.fit_transform(x)
    assert isinstance(y, torch.Tensor)
    assert y.shape == x.shape


@pytest.mark.parametrize("cls", [HistogramMatching, Macenko, Reinhard])
def test_fit_backend_keeps_cuda_device_index(cls, monkeypatch):
    # Needs no GPU: creating the backend allocates nothing.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    n = cls(device="cuda:1", backend="torch")
    assert n._get_backend_for_computation_torch().device == torch.device("cuda:1")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
@pytest.mark.parametrize("cls", [HistogramMatching, Macenko, Reinhard])
def test_fit_uses_only_the_normalizer_device(cls):
    current = torch.cuda.current_device()
    other = f"cuda:{1 if current == 0 else 0}"
    x = (torch.rand(1, 3, 64, 64) * 255).round().to(torch.uint8).to(other)
    allocations = torch.cuda.memory_stats(current).get("allocation.all.allocated", 0)

    n = cls(device=other, backend="torch").fit(x)

    stored = [item for value in vars(n).values() for item in (value if isinstance(value, list) else [value])]
    assert {str(item.device) for item in stored if torch.is_tensor(item)} == {other}
    assert torch.cuda.memory_stats(current).get("allocation.all.allocated", 0) == allocations
