# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""What ``torch_cuda`` reports when the compiled module fails to load, was built with another torch release, or was not built."""

from __future__ import annotations

import importlib.machinery
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
_MAJOR, _MINOR = (int(part) for part in torch.__version__.split(".")[:2])

# Runs in a fresh interpreter: the extension is imported once per process.
_SCRIPT = """
import importlib
import json
import warnings

import torch

torch.cuda.is_available = lambda: True  # reach the CUDA branch of auto-selection on any machine

from stainx import Reinhard

result = {}
try:
    importlib.import_module("stainx_cuda_torch.stainx_cuda_torch")
except ImportError as error:
    result["loader_error"] = str(error)
try:
    Reinhard(device="cuda", backend="torch_cuda")
except ImportError as error:
    result["error"] = str(error)
    result["cause"] = None if error.__cause__ is None else str(error.__cause__)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result["backend"] = Reinhard(device="cuda").backend
result["warnings"] = [str(w.message) for w in caught if w.category is RuntimeWarning]
print(json.dumps(result))
"""


def _run_with_extension_package(tmp_path: Path, compiled_module: bytes | None, suffix: str = importlib.machinery.EXTENSION_SUFFIXES[0]) -> dict:
    """Run ``_SCRIPT`` against a copy of ``stainx_cuda_torch`` holding ``compiled_module``."""
    package = tmp_path / "stainx_cuda_torch"
    package.mkdir()
    shutil.copy(_SRC_DIR / "stainx_cuda_torch" / "__init__.py", package)
    if compiled_module is not None:
        (package / f"stainx_cuda_torch{suffix}").write_bytes(compiled_module)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(_SRC_DIR)])}
    completed = subprocess.run([sys.executable, "-c", _SCRIPT], cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_load_error_is_reported(tmp_path):
    result = _run_with_extension_package(tmp_path, compiled_module=b"not a shared library")

    assert result["loader_error"] in result["error"]
    assert result["cause"] == result["loader_error"]
    assert result["backend"] == "torch"
    assert len(result["warnings"]) == 1
    assert result["loader_error"] in result["warnings"][0]


def _module_built_with(torch_version: str | None) -> bytes:
    """Python stand-in for a compiled module built with ``torch_version`` (``None``: one that records no version)."""
    source = "histogram_matching = macenko = macenko_fast = reinhard = print\n"
    if torch_version is not None:
        source += f"torch_version = {torch_version!r}\n"
    return source.encode()


@pytest.mark.parametrize("built_with", [f"{_MAJOR}.{_MINOR + 1}.0", f"{_MAJOR + 1}.{_MINOR}.0", None], ids=["other-minor", "other-major", "no-version"])
def test_build_for_another_torch_release_is_not_used(tmp_path, built_with):
    result = _run_with_extension_package(tmp_path, _module_built_with(built_with), suffix=".py")

    message = f"it was built with torch {built_with or 'unknown'} and the installed torch is {torch.__version__}"
    assert message in result["error"]
    assert result["cause"] == message
    assert result["backend"] == "torch"
    assert len(result["warnings"]) == 1
    assert message in result["warnings"][0]


def test_build_for_the_same_torch_minor_release_is_used(tmp_path):
    result = _run_with_extension_package(tmp_path, _module_built_with(f"{_MAJOR}.{_MINOR}.99"), suffix=".py")

    assert "error" not in result
    assert result["backend"] == "torch_cuda"
    assert result["warnings"] == []


def test_extension_not_built_does_not_warn(tmp_path):
    result = _run_with_extension_package(tmp_path, compiled_module=None)

    assert "requires the stainx_cuda_torch extension" in result["error"]
    assert "STAINX_REQUIRE_CUDA=1" in result["error"]  # says how to rebuild
    assert result["cause"] is None
    assert result["backend"] == "torch"
    assert result["warnings"] == []
