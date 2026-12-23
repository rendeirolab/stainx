# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""Creating a ``torch_cuda`` normalizer leaves ``LD_LIBRARY_PATH`` alone, and the extension loads without it."""

import os
import subprocess
import sys

import pytest
import torch

# Runs in a fresh interpreter: stainx_cuda_torch is imported once per process.
_SCRIPT = """
import os
import sys

# Changing the variable here does not affect this process's loader, which read it at the start.
os.environ.pop("LD_LIBRARY_PATH", None)
if sys.argv[1:]:
    os.environ["LD_LIBRARY_PATH"] = sys.argv[1]
before = os.environ.get("LD_LIBRARY_PATH")

import stainx_cuda_torch  # first, so that it cannot rely on an earlier `import torch`
from stainx import Reinhard

try:
    Reinhard(device="cuda", backend="torch_cuda")
except ImportError:
    pass  # the extension is not built

assert stainx_cuda_torch.LOAD_ERROR is None, stainx_cuda_torch.LOAD_ERROR
assert os.environ.get("LD_LIBRARY_PATH") == before, os.environ.get("LD_LIBRARY_PATH")
"""


@pytest.mark.parametrize("value", [[], ["/nonexistent"]], ids=["unset", "set"])
def test_ld_library_path_is_not_modified(tmp_path, value):
    # Start without torch/lib, which `make test` and CI add: the extension has to load without it.
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    start_path = os.pathsep.join(p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p != torch_lib)
    env = {**os.environ, "LD_LIBRARY_PATH": start_path, "PYTHONPATH": os.pathsep.join(sys.path)}
    completed = subprocess.run([sys.executable, "-c", _SCRIPT, *value], cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
