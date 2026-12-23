# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""``conftest.py`` must not let ``src/`` hide the extension of a non-editable install."""

import importlib.util
import runpy
import shutil
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import pytest


@pytest.mark.parametrize(("src_built", "installed_built", "expected"), [(False, True, "site-packages"), (True, True, "src"), (False, False, "src")])
def test_which_copy_is_imported(tmp_path, monkeypatch, src_built, installed_built, expected):
    conftest = tmp_path / "tests" / "conftest.py"
    conftest.parent.mkdir()
    shutil.copy(Path(__file__).with_name("conftest.py"), conftest)
    for root, built in (("src", src_built), ("site-packages", installed_built)):
        package = tmp_path / root / "stainx_cuda_torch"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        if built:
            (package / f"stainx_cuda_torch{EXTENSION_SUFFIXES[0]}").touch()
    monkeypatch.delitem(sys.modules, "stainx_cuda_torch", raising=False)
    monkeypatch.setattr(sys, "path", [str(tmp_path / "site-packages"), *sys.path])

    runpy.run_path(str(conftest))

    assert Path(importlib.util.find_spec("stainx_cuda_torch").origin) == tmp_path / expected / "stainx_cuda_torch" / "__init__.py"
