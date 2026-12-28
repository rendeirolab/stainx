# Changelog

## [0.1.7] - 2026-12-28

### Fixed

The first seven fixes change output values.

- `HistogramMatching`: the largest source value maps to the largest reference value, not to 255
- `Reinhard`, `Macenko`: a single-colour tile is returned unchanged; before, the result depended on the backend and device
- `Macenko`: negative pixels are clamped to 0, and NaN and +inf pixels are left out of the statistics and stay NaN in the output (before: `LinAlgError` or all-NaN output); `ValueError` is raised when fewer than 3 finite pixels remain
- `torch_cuda`: the kernels run on the device of the input tensor, so results are also right when it is not the current GPU
- `Reinhard`, `HistogramMatching`: `transform` takes the source statistics of each image, so an output no longer depends on the rest of the batch
- `Reinhard`, `Macenko`: `uint8` output is rounded to the nearest level, not truncated
- `Macenko`: a tile with less than 1 % stained pixels is returned unchanged; `fit` raises `ValueError` for a reference without stain
- `Reinhard` (`torch` backend): the gradient with respect to a float input is finite, not NaN
- `Macenko` (`torch` backend): no error on CUDA under `torch.use_deterministic_algorithms(True)`
- `fit` stores the reference statistics on the normalizer's device, not on the current GPU
- `torch_cuda`: an extension that fails to load is reported with its load error; `backend="torch_cuda"` raises `ImportError`, auto-selection warns and uses `torch`
- Loading the CUDA extension no longer changes `LD_LIBRARY_PATH`
- `numpy` is declared as a runtime dependency
- `LICENSE` holds the full GPL-3.0 text
- `transform` returns a contiguous tensor with the input dtype (before: `torch_cuda` `Reinhard` and `HistogramMatching` changed the float dtype)
- An empty batch returns an empty batch instead of a CUDA error
- The CUDA extension is built against the installed torch with pip and with `uv pip install .` in a clone
- A CUDA extension built for another torch minor release is not used, and the message names both versions

### Changed

- The CUDA extension is compiled as C++20 with torch 2.14 or later
- The CUDA build honours `TORCH_CUDA_ARCH_LIST`, and default builds include PTX
- `fit` and `transform` check their input the same way on every backend and raise `TypeError` or `ValueError`; `HistogramMatching` needs as many channels as its reference

### Added

- `STAINX_REQUIRE_CUDA=1` makes an install fail when the CUDA extension cannot be built

## [0.1.6] - 2026-08-09

### Added

- bioRxiv / DOI badges on README and docs home; Citation section with preprint link
  ([10.64898/2026.08.06.743198](https://www.biorxiv.org/content/10.64898/2026.08.06.743198v1))

## [0.1.5] - 2026-08-09

Not published to PyPI: CI failed on its merge commit. Its change is part of 0.1.6.

### Added

- LazySlide + StainX tutorial notebook (`examples/lazyslide_stainx_normalization_tutorial.ipynb`) under Notebook nav (pre-executed outputs)

## [0.1.4] - 2026-08-06

### Added

- Examples notebook (`examples/visualize_normalization.ipynb`) rendered in docs via mkdocs-jupyter (nav: Notebook)

### Changed

- Docs alignment: API pages use mkdocstrings; backends documented as `"torch"` / `"torch_cuda"`;
  add `StainNormalizerTransform` API page; install/README state CUDA build gates and PyPI sdist;
  examples/quickstart use `torch.rand`; correctness thresholds and synthetic HE fixtures documented;
  benchmark page uses Pareto SVG with manuscript-style caption

## [0.1.3] - 2026-07-30

### Changed

- Docs MkDocs theme primary set to logo deep purple `#412B73` (accent `#B166A6`)
- White drop-shadow on header logo so it separates from the purple title bar

## [0.1.2] - 2026-07-30

### Changed

- Macenko pure CUDA cov / analytic 3×3 eigh kernels live under `csrc/macenko.cu` (Torch wrapper includes them; ATen pipeline unchanged)
- Docs MkDocs theme primary/accent color set to `#ffc3e0` (custom CSS)

## [0.1.1] - 2026-07-30

### Changed

- Replace package logo with new `StainX-logo.svg` (README, docs, MkDocs theme logo/favicon)

## [0.1.0] - 2026-07-20

### Breaking

- **Torch-only**: removed CuPy backends, `stainx_cuda_cupy`, and `stainx[cupy]`
- Valid backends are now only `"torch"` and `"torch_cuda"`
- No backward compatibility with 0.0.x import paths or CuPy array inputs
- **Input range is dtype-gated**: `uint8` → `[0, 255]`; **float is always treated as `[0, 1]`** (no `max()>1` / `amax()` heuristic). Calling `.float()` on uint8 without `/255` is silently wrong — keep `uint8` or scale explicitly. ColorJitter may push floats slightly above 1; that is fine and is not treated as a `[0, 255]` signal.
- **Migration**: CuPy users should pin `stainx<0.1` or switch inputs/backends to Torch (`backend="torch"` / `"torch_cuda"`)

### Added

- Public `StainNormalizerTransform` (`mode="reference"` | `"batch"`) for DataLoader pipelines (`normalize_to_0_1` defaults to `True` for Macenko)
- `torch_cuda` Macenko CUDA kernel (fp64 covariance + analytic 3×3 eigh + on-device concentration solve); optional `precision="fast"` (fp32 cov/eigh, fp16 pixels)

### Removed

- `stainx.viz` / `stainx[viz]` (matplotlib helpers)

### Testing

- Correctness suite compares each normalizer × backend (`torch`, `torch_cuda`) to external baselines (torchstain / skimage) with **absolute** tolerances: Reinhard/HM `atol=1`; Macenko `atol=2` plus HE/maxC `allclose` and MAE ≤ `0.35`
- Macenko correctness uses **synthetic Beer–Lambert H&E tiles** instead of random RGB noise: noise gives a near-isotropic OD covariance with degenerate leading eigenvectors, so the stain plane (and H/E split) is eigensolver-dependent and parity there is ill-posed

### Fixed

- Macenko: remove reconstructed OD≥0 clamp so RGB can exceed `Io` (torchstain parity)
- Macenko: always use `lstsq` (drop `pinv`/cond fallback)
- Macenko (`torch` backend): run 3×3 `eigh` on Torch CPU to avoid GPU plane flips when eigenvalues are nearly degenerate

### Changed

- Version bump to 0.1.0
- Install docs emphasize `make install*` and Linux-first support (macOS/Windows best-effort)
- Silent backend selection (no print side-effect on init)
- `make build` syncs `--group dev` instead of `--all-groups`
- Pin correctness/benchmark dependency `torchstain==1.4.1`
- `torch_cuda` Macenko is a fully on-GPU path (custom fp64 covariance reduction + analytic 3×3 symmetric eigendecomposition matching `torch.linalg.eigh` to machine precision + on-device concentration solve) — no per-image CPU round-trip. Historical internal timing vs the previous ATen/CPU-offload path was ~5–9× on an RTX A6000 (e.g. 555 → 5177 img/s at 64×150²); regenerate with `benchmarks/benchmark_stainx_backend.py` for current hardware
