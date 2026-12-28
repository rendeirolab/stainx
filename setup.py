# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.

"""Build CUDA extension for stainx if CUDA is available."""
# To build the extention: `python setup.py build_ext --inplace`

import contextlib
import os
import re
from pathlib import Path
from typing import ClassVar

import torch
import torch.utils.cpp_extension as torch_cpp_ext
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# PyTorch wheels pin a CUDA runtime (e.g. 12.8); local nvcc may be newer (e.g. 13.0).
torch_cpp_ext._check_cuda_version = lambda *_args, **_kwargs: None

# PyTorch headers require C++20 from 2.14 on. Only major.minor is compared, so that pre-releases such as 2.14.0a0 count as 2.14.
CXX_STD_FLAG = "-std=c++20" if tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 14) else "-std=c++17"

# By default an install without nvcc or without a visible GPU succeeds without the CUDA extension. With STAINX_REQUIRE_CUDA=1 it
# fails instead, and when no GPU is visible the extension is built for TORCH_CUDA_ARCH_LIST.
REQUIRE_CUDA = os.environ.get("STAINX_REQUIRE_CUDA", "").lower() in ("1", "true", "yes", "on")


def stop_required_build(reason: str):
    """Fail the build: STAINX_REQUIRE_CUDA asks for an extension that cannot be built."""
    raise SystemExit(f"STAINX_REQUIRE_CUDA is set, but the stainx_cuda_torch extension cannot be built: {reason}.")


def get_version_from_pyproject():
    """Read version from pyproject.toml (single source of truth)."""
    import tomllib

    project_root = Path(__file__).parent
    pyproject_path = project_root / "pyproject.toml"
    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)
        return data["project"]["version"]


class CUDADeviceInfo:
    """Handles CUDA device detection and information retrieval."""

    def __init__(self):
        self.cuda_available = torch.cuda.is_available()
        if not self.cuda_available:
            print("CUDA device not available at build time. Will build for architectures specified in TORCH_CUDA_ARCH_LIST or common architectures.")
            self.device = None
            self.device_name = None
            self.device_capability = None
            # Use a default architecture for define_macros (actual archs come from TORCH_CUDA_ARCH_LIST)
            self.compute_capability = 75  # Default fallback
            return

        self.device = torch.cuda.current_device()
        self.device_name = torch.cuda.get_device_name(self.device)
        self.device_capability = torch.cuda.get_device_capability(self.device)
        self.compute_capability = self._detect_compute_capability()

    def _detect_compute_capability(self):
        """Detect compute capability from current device."""
        major, minor = torch.cuda.get_device_capability(self.device)
        return major * 10 + minor

    def print_info(self):
        """Print device information."""
        if self.cuda_available:
            print("Building CUDA extension...")
            print(f"Current device: {self.device_name}")
            print(f"Current CUDA capability: {self.device_capability}")
            print(f"Detected compute capability: {self.compute_capability}")
        else:
            print("Building CUDA extension (CUDA device not available at build time)...")
            if "TORCH_CUDA_ARCH_LIST" in os.environ:
                print(f"Using TORCH_CUDA_ARCH_LIST: {os.environ['TORCH_CUDA_ARCH_LIST']}")


class PyTorchVersionChecker:
    """Handles PyTorch version checking and validation."""

    MIN_MAJOR = 2
    MIN_MINOR = 0

    def __init__(self):
        self.version = torch.__version__
        self.major, self.minor = self._parse_version()

    def _parse_version(self):
        """Parse PyTorch version string."""
        m = re.match(r"^(\d+)\.(\d+)", self.version)
        if not m:
            raise RuntimeError(f"Cannot parse PyTorch version '{self.version}'")
        return tuple(map(int, m.groups()))

    def check(self):
        """Check if PyTorch version meets requirements."""
        print(f"PyTorch version: {self.version}")
        if self.major < self.MIN_MAJOR or (self.major == self.MIN_MAJOR and self.minor < self.MIN_MINOR):
            print(f"Warning: PyTorch version {self.version} may not be fully supported. Recommended: >= {self.MIN_MAJOR}.{self.MIN_MINOR}")


class NVCCFlagsManager:
    """Manages NVCC compilation flags."""

    UNWANTED_FLAGS: ClassVar[list[str]] = ["-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__"]

    BASE_FLAGS: ClassVar[list[str]] = ["--expt-relaxed-constexpr", "--use_fast_math", CXX_STD_FLAG, "-O3", "-DNDEBUG", "-Xcompiler", "-funroll-loops", "-Xcompiler", "-ffast-math", "-Xcompiler", "-finline-functions"]

    def __init__(self):
        self._remove_unwanted_flags()

    def _remove_unwanted_flags(self):
        """Remove unwanted PyTorch NVCC flags."""
        for flag in self.UNWANTED_FLAGS:
            with contextlib.suppress(ValueError):
                torch_cpp_ext.COMMON_NVCC_FLAGS.remove(flag)

    def get_flags(self):
        """Return the NVCC flags, without any architecture option.

        PyTorch adds -gencode from TORCH_CUDA_ARCH_LIST, but only if no flag here contains "arch".
        """
        return self.BASE_FLAGS.copy()


class CUDAExtensionBuilder:
    """Builds and configures the CUDA extension."""

    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.device_info = CUDADeviceInfo()
        self.version_checker = PyTorchVersionChecker()
        self.flags_manager = NVCCFlagsManager()

    def build(self):
        """Build the CUDA extension configuration."""
        # Check if nvcc is available (required for compilation)
        import shutil

        nvcc_path = shutil.which("nvcc")

        # Also check if CUDA_HOME is set and has nvcc
        if not nvcc_path and "CUDA_HOME" in os.environ:
            cuda_home = Path(os.environ["CUDA_HOME"])
            potential_nvcc = cuda_home / "bin" / "nvcc"
            if potential_nvcc.exists():
                nvcc_path = str(potential_nvcc)

        if not nvcc_path:
            if REQUIRE_CUDA:
                stop_required_build("nvcc was not found. Add the CUDA toolkit's bin directory to PATH, or set CUDA_HOME to the toolkit directory (often /usr/local/cuda)")
            print("=" * 80)
            print("CUDA extension build skipped: NVIDIA CUDA toolkit not found")
            print("=" * 80)
            print("The CUDA extension requires the NVIDIA CUDA toolkit (nvcc compiler) to build.")
            print("PyTorch bundles CUDA runtime libraries but not the full toolkit needed for compilation.")
            print()
            print("To build the CUDA extension, please:")
            print("  1. Install the NVIDIA CUDA toolkit matching your PyTorch CUDA version")
            print(f"     (PyTorch was built with CUDA {torch.version.cuda})")
            print("  2. Ensure nvcc is in your PATH or set CUDA_HOME environment variable")
            print("=" * 80)
            return []

        # Print device and version info
        self.device_info.print_info()
        self.version_checker.check()

        nvcc_flags = self.flags_manager.get_flags()

        # Define source files - use relative paths from setup.py directory
        source_files = ["bindings.cpp", "histogram_matching.cu", "reinhard.cu", "macenko.cu"]
        sources = [str(Path("src") / "stainx_cuda_torch" / "csrc" / f) for f in source_files]

        # Include directories - the PyTorch wrapper directory and project root (for csrc includes)
        include_dirs = [
            str(Path("src") / "stainx_cuda_torch" / "csrc"),
            str(self.project_root),  # Project root for including csrc/ files
        ]

        # Try to create and build the extension
        try:
            extension = CUDAExtension(name="stainx_cuda_torch.stainx_cuda_torch", sources=sources, include_dirs=include_dirs, define_macros=[("TARGET_CUDA_ARCH", str(self.device_info.compute_capability))], extra_compile_args={"cxx": [CXX_STD_FLAG, "-O3", "-DNDEBUG"], "nvcc": nvcc_flags}, extra_link_args=["-lcudart"])
            return [extension]
        except (OSError, RuntimeError) as e:
            if REQUIRE_CUDA:
                raise
            print("=" * 80)
            print("CUDA extension build failed")
            print("=" * 80)
            print(f"Error: {e}")
            print()
            print("The CUDA extension could not be built. Common causes:")
            print("  - CUDA toolkit version mismatch with PyTorch")
            print(f"  - PyTorch was built with CUDA {torch.version.cuda}")
            print("  - Missing CUDA development libraries")
            print()
            print("Please install the NVIDIA CUDA toolkit matching your PyTorch version.")
            print("The CUDA extension will be skipped and the package will work with PyTorch backend only.")
            print("=" * 80)
            return []

    def get_build_ext_class(self):
        """Get the build extension class with ninja support."""
        use_ninja = os.environ.get("USE_NINJA", "true").lower() == "true"
        return BuildExtension.with_options(use_ninja=use_ninja)


# Automatically detect and set CUDA architectures (like torch-floating-point)
if torch.cuda.is_available() and "TORCH_CUDA_ARCH_LIST" not in os.environ:
    from torch import cuda

    arch_list = []
    for i in range(cuda.device_count()):
        capability = cuda.get_device_capability(i)
        arch = f"{capability[0]}.{capability[1]}"
        arch_list.append(arch)

    # Add PTX for the highest architecture for forward compatibility
    if arch_list:
        highest_arch = arch_list[-1]
        arch_list.append(f"{highest_arch}+PTX")

    os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(arch_list)
    print(f"Setting TORCH_CUDA_ARCH_LIST={os.environ['TORCH_CUDA_ARCH_LIST']}")

# Set PyTorch library path for runtime linking
torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")
if "LD_LIBRARY_PATH" not in os.environ:
    os.environ["LD_LIBRARY_PATH"] = torch_lib_path
else:
    os.environ["LD_LIBRARY_PATH"] = f"{torch_lib_path}:{os.environ['LD_LIBRARY_PATH']}"

# Try to auto-detect CUDA_HOME if not set and CUDA is available
# This is optional - the build() method will check for nvcc directly
if torch.cuda.is_available() and "CUDA_HOME" not in os.environ:
    import shutil

    # Try to find nvcc in PATH and derive CUDA_HOME from it
    nvcc_path = shutil.which("nvcc")
    if nvcc_path:
        # nvcc is typically in CUDA_HOME/bin/nvcc
        nvcc_bin_dir = Path(nvcc_path).parent
        potential_cuda_home = nvcc_bin_dir.parent
        # Validate it looks like a CUDA installation
        if (potential_cuda_home / "lib").exists() or (potential_cuda_home / "include").exists():
            os.environ["CUDA_HOME"] = str(potential_cuda_home)
            print(f"Auto-detected CUDA_HOME={os.environ['CUDA_HOME']} from nvcc at {nvcc_path}")

if torch.cuda.is_available() or REQUIRE_CUDA:
    if torch.cuda.is_available():
        print("CUDA detected; building optional stainx_cuda_torch extension.")
    elif torch.version.cuda is None:
        stop_required_build(f"PyTorch {torch.__version__} of the build environment is built without CUDA. To build with the installed PyTorch, pass --no-build-isolation to pip or uv")
    elif not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        stop_required_build("PyTorch sees no CUDA GPU. To build for GPUs of another machine, list their compute capabilities in TORCH_CUDA_ARCH_LIST")
    project_root = Path(__file__).parent
    builder = CUDAExtensionBuilder(project_root)
    extensions = builder.build()
    build_ext = builder.get_build_ext_class()
else:
    print("No CUDA detected; installing Torch-backend-only package (extension skipped).")
    extensions = []
    build_ext = BuildExtension.with_options(use_ninja=os.environ.get("USE_NINJA", "true").lower() == "true")

# Package discovery - use find_packages to automatically discover all packages and subpackages
packages = find_packages(where="src")
# Ensure stainx_cuda_torch is included even if discovery misses it
if "stainx_cuda_torch" not in packages:
    packages.append("stainx_cuda_torch")

with open("README.md") as f:
    long_description = f.read()

setup_kwargs = {
    "packages": packages,
    "package_dir": {"": "src"},
    "zip_safe": False,
    "version": get_version_from_pyproject(),
    "python_requires": ">=3.11",
    "description": "GPU-accelerated stain normalization",
    "author": "Samir Moustafa",
    "author_email": "smoustafa@cemm.oeaw.ac.at",
    "url": "https://github.com/rendeirolab/stainx",
    "long_description": long_description,
    "long_description_content_type": "text/markdown",
    "classifiers": [
        "Environment :: GPU :: NVIDIA CUDA",
        "Intended Audience :: Developers",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Scientific/Engineering",
        "Topic :: Software Development",
    ],
}

# Always include extension (like torch-floating-point)
setup_kwargs["ext_modules"] = extensions
cmdclass = {"build_ext": build_ext}
setup_kwargs["cmdclass"] = cmdclass

setup(**setup_kwargs)
