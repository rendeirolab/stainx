# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""Macenko with ``torch.use_deterministic_algorithms(True)``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.torch_interface.test_correctness_against_references import _synthetic_he_tile

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"

# Runs in a fresh interpreter: CUBLAS_WORKSPACE_CONFIG is read once per process.
_SCRIPT = """
import sys

import torch

from stainx import Macenko

device = sys.argv[1]
reference, source = (tile.to(device) for tile in torch.load(sys.argv[2]))
expected = Macenko(device=device, backend="torch").fit(reference).transform(source)

torch.use_deterministic_algorithms(True)
result = Macenko(device=device, backend="torch").fit(reference).transform(source)

# Output is ~[0, 255]; the CPU least-squares solve is not bit-reproducible.
torch.testing.assert_close(result, expected, rtol=0, atol=1e-2)
"""

no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
no_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is not available")


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=no_cuda), pytest.param("mps", marks=no_mps)])
def test_runs_with_deterministic_algorithms(device, tmp_path):
    tiles = tmp_path / "tiles.pt"
    torch.save((_synthetic_he_tile(64, 64, seed=42), _synthetic_he_tile(64, 64, seed=123).float() / 255.0), tiles)
    env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONPATH": str(_SRC_DIR)}

    completed = subprocess.run([sys.executable, "-c", _SCRIPT, device, str(tiles)], cwd=tmp_path, env=env, capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr
