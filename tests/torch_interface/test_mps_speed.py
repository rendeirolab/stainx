# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""Work that the torch backend does on the CPU for an MPS normalizer, because that is faster.

The output stays on MPS and has the values of ``device="cpu"`` (up to float rounding).
"""

from __future__ import annotations

import pytest
import torch

from stainx import HistogramMatching, Macenko
from stainx.backends.torch_backend import MacenkoTorch
from tests.torch_interface.test_correctness_against_references import _synthetic_he_tile

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")


def _tiles(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """A reference tile and a batch of two source tiles on the CPU, the second tile of a single colour."""
    reference = _synthetic_he_tile(64, 64, seed=42)
    source = torch.cat([_synthetic_he_tile(64, 64, seed=123), torch.full((1, 3, 64, 64), 230, dtype=torch.uint8)])
    if dtype == torch.uint8:
        return reference, source
    return reference.float() / 255.0, source.float() / 255.0


def _transform(cls, device: str, dtype: torch.dtype) -> torch.Tensor:
    reference, source = _tiles(dtype)
    return cls(device=device, backend="torch").fit(reference.to(device)).transform(source.to(device))


def _assert_same(result: torch.Tensor, expected: torch.Tensor) -> None:
    """Within one grey level for uint8, within float rounding otherwise."""
    assert result.device.type == "mps"
    assert result.dtype == expected.dtype
    atol = 1.0 if expected.dtype == torch.uint8 else 1e-2
    torch.testing.assert_close(result.cpu().float(), expected.float(), rtol=0, atol=atol)


@pytest.fixture
def macenko_devices(monkeypatch):
    """The device type of the pixels each time Macenko converts them to float, in fit and in transform."""
    devices = []
    to_float = MacenkoTorch.normalize_to_float_torch

    def record(images):
        devices.append(images.device.type)
        return to_float(images)

    monkeypatch.setattr(MacenkoTorch, "normalize_to_float_torch", staticmethod(record))
    return devices


@pytest.fixture
def deterministic_algorithms():
    enabled = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(enabled)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_histogram_matching_counts_on_the_cpu(monkeypatch, dtype):
    expected = _transform(HistogramMatching, "cpu", dtype)

    devices = []
    bincount, scatter_add = torch.bincount, torch.Tensor.scatter_add_

    def record_bincount(values, *args, **kwargs):
        devices.append(values.device.type)
        return bincount(values, *args, **kwargs)

    def record_scatter_add(counts, *args):
        devices.append(counts.device.type)
        return scatter_add(counts, *args)

    monkeypatch.setattr(torch, "bincount", record_bincount)
    monkeypatch.setattr(torch.Tensor, "scatter_add_", record_scatter_add)
    # transform counts on the CPU only with the torch versions whose MPS scatter_add_ is slow.
    monkeypatch.setattr(torch, "__version__", torch.torch_version.TorchVersion("2.12.1"))
    result = _transform(HistogramMatching, "mps", dtype)

    assert set(devices) == {"cpu"}
    _assert_same(result, expected)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_macenko_transforms_small_tiles_on_the_cpu(macenko_devices, dtype):
    expected = _transform(Macenko, "cpu", dtype)
    macenko_devices.clear()

    result = _transform(Macenko, "mps", dtype)

    assert macenko_devices == ["mps", "cpu"]  # fit, then transform
    _assert_same(result, expected)


@pytest.mark.usefixtures("deterministic_algorithms")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_macenko_transforms_large_tiles_on_mps(monkeypatch, macenko_devices, dtype):
    expected = _transform(Macenko, "cpu", dtype)
    macenko_devices.clear()
    # Lower the limit to the tile size instead of using large tiles.
    monkeypatch.setattr(MacenkoTorch, "_MPS_MIN_PIXELS", 64 * 64)

    result = _transform(Macenko, "mps", dtype)

    assert macenko_devices == ["mps", "mps"]
    _assert_same(result, expected)
