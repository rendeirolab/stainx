# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""The setuptools build backend, asking for the installed torch instead of the newest one.

The CUDA extension is compiled against the torch of the build environment, and one compiled against a newer torch than it runs with does not load.
torch is therefore not listed in ``build-system.requires``: a fixed requirement there would conflict with the one returned here.
"""

import os
import re
import shutil
import subprocess
import sys

from setuptools.build_meta import *  # noqa: F403


def _torch_requirement() -> str:
    # setup.py builds the extension only with nvcc; without it the torch version does not matter.
    if shutil.which("nvcc") or "CUDA_HOME" in os.environ:
        # pip runs this with the interpreter it installs into and hides that interpreter's packages through PYTHON* variables, which -E ignores.
        query = [sys.executable, "-E", "-c", "from importlib.metadata import version; print(version('torch'))"]
        installed = subprocess.run(query, capture_output=True, text=True, check=False).stdout.strip()
        # Releases only: development, pre-release and vendor builds are usually not on the package index.
        release = re.fullmatch(r"(\d+\.\d+\.\d+)(\.post\d+)?(\+.*)?", installed)
        if release:
            return f"torch=={release[1]}"
    return "torch>=2.0.0"


def get_requires_for_build_wheel(config_settings=None):  # noqa: ARG001
    # Not passed on to setuptools: it runs setup.py to collect requirements, and setup.py imports torch.
    return [_torch_requirement()]


get_requires_for_build_editable = get_requires_for_build_sdist = get_requires_for_build_wheel
