# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""``setup.py`` skips a CUDA extension that it cannot build, and fails instead with ``STAINX_REQUIRE_CUDA=1``."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("setuptools")  # setup.py cannot run without it

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BUILD_VARIABLES = ("CUDA_HOME", "CUDA_PATH", "STAINX_REQUIRE_CUDA", "TORCH_CUDA_ARCH_LIST")


def _run_setup(**variables: str) -> subprocess.CompletedProcess:
    """Run ``setup.py`` with no visible GPU. ``--version`` decides about the extension without writing anything."""
    env = {name: value for name, value in os.environ.items() if name not in _BUILD_VARIABLES}
    env.update(CUDA_VISIBLE_DEVICES="", **variables)
    return subprocess.run([sys.executable, "setup.py", "--version"], cwd=_REPO_ROOT, env=env, capture_output=True, text=True, check=False)


def test_extension_is_skipped_by_default():
    completed = _run_setup()

    assert completed.returncode == 0, completed.stderr
    assert "extension skipped" in completed.stdout


def test_required_extension_without_a_gpu_fails():
    completed = _run_setup(STAINX_REQUIRE_CUDA="1")

    assert completed.returncode != 0
    assert "STAINX_REQUIRE_CUDA is set, but the stainx_cuda_torch extension cannot be built" in completed.stderr


@pytest.mark.skipif(torch.version.cuda is None, reason="PyTorch is built without CUDA")
def test_required_extension_without_nvcc_fails(tmp_path):
    completed = _run_setup(STAINX_REQUIRE_CUDA="1", TORCH_CUDA_ARCH_LIST="8.0", PATH=str(tmp_path))

    assert completed.returncode != 0
    assert "nvcc was not found" in completed.stderr


@pytest.mark.skipif(torch.version.cuda is None or shutil.which("nvcc") is None, reason="needs a CUDA build of PyTorch and nvcc")
def test_required_extension_without_a_gpu_is_configured_for_the_arch_list():
    completed = _run_setup(STAINX_REQUIRE_CUDA="1", TORCH_CUDA_ARCH_LIST="8.0")

    assert completed.returncode == 0, completed.stderr
    assert "Building CUDA extension (CUDA device not available at build time)" in completed.stdout
