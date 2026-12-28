# Installation

## Requirements

- Python >= 3.11
- PyTorch >= 2.0.0
- Optional CUDA extension (`torch_cuda` / `stainx_cuda_torch`): a CUDA-capable GPU
  visible to PyTorch at **build** time (`torch.cuda.is_available()`) **and** `nvcc`
  on `PATH` (or under `CUDA_HOME`)

## Platform support

| Platform | Support | CI coverage |
|----------|---------|-------------|
| Linux + CUDA | Primary — Torch + optional CUDA extension | GPU job (Python 3.12) |
| Linux CPU | Primary — Torch backend | Python 3.11–3.13 |
| Windows | Torch path (CUDA extension not guaranteed) | Python 3.11–3.12 (CPU) |
| macOS (MPS / CPU) | Best-effort Torch path (no CUDA extension) | Not in CI |

## Install from PyPI

```bash
pip install stainx
```

PyPI ships an **sdist** (source distribution), not prebuilt CUDA wheels. A plain
`pip install` gives the Torch backends. The `torch_cuda` extension compiles on
your machine only when the CUDA build gates above are met.

## Require the CUDA extension

When `nvcc` is not found, or PyTorch sees no GPU, the install still succeeds, with
the Torch backends only, and pip shows why only with `-v`. Set
`STAINX_REQUIRE_CUDA=1` to make the install fail with the reason instead.

pip and uv cache the wheel they built and install it again later, also once `nvcc`
is there. Remove it first:

```bash
pip cache remove stainx    # uv: uv cache clean stainx
STAINX_REQUIRE_CUDA=1 pip install stainx
```

If stainx is already installed, rebuild it against the installed PyTorch (this
needs `setuptools` and `wheel` in the environment):

```bash
pip cache remove stainx
STAINX_REQUIRE_CUDA=1 pip install --force-reinstall --no-deps --no-build-isolation stainx
```

Where no GPU is visible, for example in a container build or on a login node, also
list the compute capabilities to build for:

```bash
STAINX_REQUIRE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.0;8.6+PTX" pip install stainx
```

## Install from source (recommended)

```bash
git clone https://github.com/rendeirolab/stainx.git
cd stainx
make install          # editable + best-effort CUDA build
make install-dev      # + test/docs tooling
```

The Makefile never fails the install if CUDA/`nvcc` is missing — you continue with
the Torch backend only, unless `STAINX_REQUIRE_CUDA=1` is set.

Equivalent pip flow:

```bash
pip install .
# or editable
pip install -e .
python setup.py build_ext --inplace  # optional; skipped when CUDA gates fail
```

Note: bare `pip install .` can still fail if CUDA gates pass but the compile fails.
Prefer `make install` for best-effort builds.

## PyTorch version

The extension is compiled against one PyTorch version, so install PyTorch first
and StainX afterwards. `pip` then builds the extension against the installed
PyTorch, and so does `uv pip install` inside a clone of this repository.

Elsewhere `uv` builds it against the newest PyTorch. In a project, add this to
`pyproject.toml` to build against the PyTorch of the project:

```toml
[tool.uv.extra-build-dependencies]
stainx = [{ requirement = "torch", match-runtime = true }]
```

Without a project, or with a nightly or other unreleased PyTorch, install
`setuptools`, `wheel` and `ninja` next to it and add `--no-build-isolation`.
`pip` reuses a wheel that it built from PyPI, so after changing the PyTorch
version run:

```bash
pip cache remove stainx
pip install --force-reinstall --no-deps stainx
```

## Verify installation

```python
import torch
from stainx import Reinhard, StainNormalizerTransform

reference = torch.rand(1, 3, 256, 256)  # float in [0, 1], NCHW
images = torch.rand(4, 3, 256, 256)

normalizer = Reinhard(device="cpu")
normalizer.fit(reference)
normalized = normalizer.transform(images)

transform = StainNormalizerTransform(method="reinhard", mode="reference", reference=reference, device="cpu")
assert transform(images).shape == images.shape
print("OK", normalized.shape)
```

## Check CUDA extension availability

```python
from stainx.backends.torch_cuda_backend import CUDA_AVAILABLE

print("torch_cuda available:", CUDA_AVAILABLE)
```

## PyTorch version of the CUDA extension

The compiled extension works with the PyTorch minor release that it was built
with: a build against 2.9.0 also runs with 2.9.1, but not with 2.10. With another
release, `backend="torch_cuda"` raises `ImportError`, and `device="cuda"` warns
and uses the `torch` backend. Rebuild the extension after you change PyTorch:

```bash
# source checkout
rm -rf build && python setup.py build_ext --inplace
# installed from PyPI (needs setuptools and wheel in the environment)
pip install --force-reinstall --no-deps --no-cache-dir --no-build-isolation stainx
```

The last two flags stop pip from reusing a cached wheel and from building against
a newer PyTorch in an isolated environment.

## GPU architectures

By default the extension is built for the GPUs visible at build time, plus PTX so
that newer GPUs can run it. To choose the targets, list their compute
capabilities in `TORCH_CUDA_ARCH_LIST` when building:

```bash
TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6+PTX" pip install .
```

## Development installation

```bash
make install-dev
# or
uv sync --group dev
pip install -e .
python setup.py build_ext --inplace  # optional best-effort CUDA build
```
