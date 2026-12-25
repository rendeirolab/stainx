# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""The build backend asks for the installed torch, so that the CUDA extension is compiled against it."""

import re
import runpy
import subprocess
import tomllib
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def get_requires(monkeypatch):
    pytest.importorskip("setuptools")
    monkeypatch.setenv("CUDA_HOME", "/nonexistent")  # a CUDA toolkit is present, as far as the backend can tell
    return runpy.run_path(str(_REPO_ROOT / "build_backend" / "stainx_build_backend.py"))["get_requires_for_build_wheel"]


def test_installed_torch_is_found_behind_pip_build_isolation(tmp_path, monkeypatch, get_requires):
    # pip hides the installed packages through PYTHONPATH; a decoy torch there must not be picked up.
    decoy = tmp_path / "torch-0.0.1.dist-info"
    decoy.mkdir()
    (decoy / "METADATA").write_text("Name: torch\nVersion: 0.0.1\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    release = torch.__version__.split("+")[0]
    if not re.fullmatch(r"\d+\.\d+\.\d+", release):
        pytest.skip("the installed torch is not a release")

    assert get_requires() == [f"torch=={release}"]


@pytest.mark.parametrize(("installed", "expected"), [("2.9.0+cu128", "torch==2.9.0"), ("2.7.1.post102", "torch==2.7.1"), ("2.10.0.dev20261201+cu128", "torch>=2.0.0"), ("2.9.0a0+git1234567", "torch>=2.0.0"), ("", "torch>=2.0.0")])
def test_only_releases_are_requested(monkeypatch, get_requires, installed, expected):
    monkeypatch.setattr(subprocess, "run", lambda *args, **_kwargs: subprocess.CompletedProcess(args, 0, stdout=f"{installed}\n"))

    assert get_requires() == [expected]


def test_any_torch_without_cuda_toolkit(monkeypatch, get_requires):
    monkeypatch.delenv("CUDA_HOME")
    monkeypatch.setenv("PATH", "")

    assert get_requires() == ["torch>=2.0.0"]


def test_torch_is_not_a_fixed_build_requirement():
    # A fixed requirement is installed first, and the one that the backend returns would conflict with it.
    with open(_REPO_ROOT / "pyproject.toml", "rb") as f:
        requirements = tomllib.load(f)["build-system"]["requires"]

    assert "torch" not in {re.match(r"[A-Za-z0-9_.-]+", requirement).group(0) for requirement in requirements}
