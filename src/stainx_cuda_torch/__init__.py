# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.
import importlib.util
from importlib.metadata import PackageNotFoundError, version

# Has to come before the compiled module: importing torch loads the libraries that the module links against.
import torch  # noqa: F401


def _get_version():
    """Get version from package metadata or pyproject.toml."""
    try:
        return version("stainx")
    except PackageNotFoundError:
        return "0.1.6"


__version__ = _get_version()

# Import the compiled CUDA extension if available and loadable
FUNCTIONS_AVAILABLE = False
LOAD_ERROR: Exception | None = None  # set if the compiled module is there but cannot be imported
histogram_matching = None
macenko = None
macenko_fast = None
reinhard = None

if importlib.util.find_spec(f"{__name__}.stainx_cuda_torch") is not None:
    try:
        from .stainx_cuda_torch import histogram_matching, macenko, macenko_fast, reinhard

        if all(callable(f) for f in [histogram_matching, macenko, macenko_fast, reinhard]):
            FUNCTIONS_AVAILABLE = True
    except Exception as error:
        # Stale/incompatible .so (ABI mismatch) — fall back to Torch backend
        LOAD_ERROR = error
        histogram_matching = None
        macenko = None
        macenko_fast = None
        reinhard = None
        FUNCTIONS_AVAILABLE = False

__all__ = ["FUNCTIONS_AVAILABLE", "LOAD_ERROR", "histogram_matching", "macenko", "macenko_fast", "reinhard"]
