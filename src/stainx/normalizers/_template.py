# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.
import warnings
from typing import Any

import torch

from stainx.base import StainNormalizerBase

_VALID_BACKENDS = frozenset({"torch", "torch_cuda"})


class NormalizerTemplate(StainNormalizerBase):
    """Template class for normalizers with Torch backend selection.

    Backends:
    - ``torch``: PyTorch ops on CPU / CUDA / MPS
    - ``torch_cuda``: compiled CUDA extension (optional). Auto-select falls back to
      ``torch`` if the extension is unavailable; ``backend="torch_cuda"`` raises.
      If the compiled module exists but fails to load, both report the load error.
    """

    def __init__(self, device: str | Any | None = None, backend: str | None = None):
        """Initialize the normalizer template.

        Args:
            device: Device specification (string or device-like object).
            backend: Backend name (``"torch"`` or ``"torch_cuda"``). If None, auto-selects.
        """
        super().__init__(device)
        if backend is not None and backend not in _VALID_BACKENDS:
            raise ValueError(f"Unsupported backend '{backend}'. Valid backends: {sorted(_VALID_BACKENDS)}")
        if backend == "torch_cuda":
            from stainx.backends.torch_cuda_backend import CUDA_AVAILABLE, CUDA_LOAD_ERROR, load_error_message

            if not CUDA_AVAILABLE:
                if CUDA_LOAD_ERROR is not None:
                    raise ImportError(f"Backend 'torch_cuda' is not available. {load_error_message()} Rebuild it or use backend='torch'.") from CUDA_LOAD_ERROR
                raise ImportError(
                    "Backend 'torch_cuda' requires the stainx_cuda_torch extension, which is not built: it is compiled at install time and needs nvcc and a visible GPU. To rebuild, run 'pip cache remove stainx' and reinstall with STAINX_REQUIRE_CUDA=1 (https://stainx.readthedocs.io/en/latest/installation/), or use backend='torch'."
                )
        self.backend = backend or self._select_backend()
        self._backend_impl = None
        self._init_algorithm_attributes()

    def _init_algorithm_attributes(self):
        """Initialize algorithm-specific attributes. Override in subclasses."""

    def _select_backend(self) -> str:
        """Select the best available backend based on device and availability."""
        device_type = None
        if hasattr(self.device, "type"):
            device_type = self.device.type
        elif isinstance(self.device, str):
            device_type = self.device.split(":")[0]

        if device_type != "cuda":
            return "torch"

        from stainx.backends.torch_cuda_backend import CUDA_AVAILABLE as TORCH_CUDA_AVAILABLE
        from stainx.backends.torch_cuda_backend import CUDA_LOAD_ERROR, load_error_message

        if TORCH_CUDA_AVAILABLE and torch.cuda.is_available():
            return "torch_cuda"
        if CUDA_LOAD_ERROR is not None and torch.cuda.is_available():
            warnings.warn(f"{load_error_message()} Using backend='torch' instead.", RuntimeWarning, stacklevel=3)
        return "torch"

    def _get_backend_impl(self):
        if self._backend_impl is None:
            if self.backend == "torch_cuda":
                cuda_class = self._get_torch_cuda_class()
                kwargs = self._get_backend_kwargs()
                self._backend_impl = cuda_class(self.device, **kwargs)
            else:
                torch_class = self._get_torch_class()
                kwargs = self._get_backend_kwargs()
                self._backend_impl = torch_class(self.device, **kwargs)
        return self._backend_impl

    def _get_torch_cuda_class(self):
        """Get the Torch CUDA backend class. Override in subclasses."""
        raise NotImplementedError("Subclasses must implement _get_torch_cuda_class")

    def _get_torch_class(self):
        """Get the Torch backend class. Override in subclasses."""
        raise NotImplementedError("Subclasses must implement _get_torch_class")

    def fit(self, images: Any) -> "NormalizerTemplate":
        """Fit the normalizer to reference images.

        Args:
            images: Input images (torch.Tensor), 4D, uint8 in [0, 255] or floating point in [0, 1].

        Returns:
            Self for method chaining.
        """
        self._check_images(images, fitting=True)
        if images.numel() == 0:
            raise ValueError(f"Cannot fit on empty images, got shape {tuple(images.shape)}")
        self._compute_reference_params(images)
        self._is_fitted = True
        return self

    def transform(self, images: Any) -> Any:
        """Transform images using the fitted normalizer.

        Args:
            images: Input images (torch.Tensor), 4D, uint8 in [0, 255] or floating point in [0, 1].

        Returns:
            Normalized images, as described in ``StainNormalizerBase.transform``.
        """
        if not self._is_fitted:
            raise ValueError("Must call fit() before transform()")

        self._check_images(images, fitting=False)
        reference_params = self._get_reference_params()
        backend_impl = self._get_backend_impl()
        # Empty input has nothing to normalize, and the CUDA kernels cannot be launched on zero pixels.
        result = images.to(self.device).clone() if images.numel() == 0 else backend_impl.transform(images, *reference_params)
        if hasattr(self, "normalize_to_0_1") and self.normalize_to_0_1:
            result = result / 255.0
        # Some paths end in a permuted view (Reinhard, channels-last histogram matching). Only those are copied.
        return result.contiguous()

    def _check_images(self, images: Any, fitting: bool) -> None:
        """Reject input that cannot be normalized, with the same error for every backend."""
        if not isinstance(images, torch.Tensor):
            raise TypeError(f"images must be a torch.Tensor, got {type(images).__name__}")
        if images.dtype != torch.uint8 and not images.is_floating_point():
            raise TypeError(f"images must be uint8 in [0, 255] or floating point in [0, 1], got {images.dtype}")
        if images.ndim != 4:
            raise ValueError(f"images must be a 4D batch, got shape {tuple(images.shape)}")
        self._check_channels(images, fitting)

    def _check_channels(self, images: torch.Tensor, fitting: bool) -> None:  # noqa: ARG002
        """Require RGB images in NCHW layout. Override in subclasses."""
        if images.shape[1] != 3:
            raise ValueError(f"images must have 3 (RGB) channels in dim 1, as (N, 3, H, W), got shape {tuple(images.shape)}")

    def _get_backend_for_computation_torch(self):
        """Get a Torch backend instance for fit-time computation."""
        torch_class = self._get_torch_class()
        kwargs = self._get_backend_kwargs()
        kwargs.pop("precision", None)  # CUDA-only kwarg; not valid for torch backend
        return torch_class(self.device, **kwargs)

    def _get_backend_kwargs(self) -> dict:
        """Override in subclasses to provide extra kwargs for backend initialization."""
        return {}

    def _compute_reference_params(self, images: Any) -> None:
        """Compute reference parameters from images. Override in subclasses."""
        raise NotImplementedError("Subclasses must implement _compute_reference_params")

    def _get_reference_params(self) -> tuple:
        """Get reference parameters for transformation. Override in subclasses."""
        raise NotImplementedError("Subclasses must implement _get_reference_params")
