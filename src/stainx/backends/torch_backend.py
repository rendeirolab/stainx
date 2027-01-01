# Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
# All rights reserved.
#
# This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
# See the LICENSE file for details.
import math

import torch


class TorchBackendBase:
    def __init__(self, device: str | torch.device | None = None):
        if device is None:
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

    @staticmethod
    def _pow_input_torch(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Input for the ``pow`` in ``torch.where(mask, pow(...), ...)``.

        The backward pass also runs through ``pow`` for the values that are not
        selected, and there a zero or negative base can make the gradient NaN, so
        they are replaced by 1. Without a gradient that would only cost time.
        """
        return torch.where(mask, values, 1.0) if values.requires_grad else values

    @staticmethod
    def rgb_to_lab_torch(rgb: torch.Tensor, channel_axis: int = 1) -> torch.Tensor:
        # uint8 is [0, 255]; float is assumed already in [0, 1] (do not use max()>1).
        rgb = rgb.float() / 255.0 if rgb.dtype == torch.uint8 else rgb.float()

        if channel_axis == -1 or (channel_axis == 3 and rgb.ndim == 4):
            rgb = rgb.permute(0, 3, 1, 2)
            needs_permute = True
        else:
            needs_permute = False

        # Gamma correction: sRGB to linear RGB
        mask = rgb > 0.04045
        linear_rgb = torch.where(mask, ((TorchBackendBase._pow_input_torch(rgb, mask) + 0.055) / 1.055) ** 2.4, rgb / 12.92)

        # RGB to XYZ conversion using einsum (highly optimized in PyTorch)
        transform_matrix = torch.tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]], dtype=rgb.dtype, device=rgb.device)

        xyz = torch.einsum("ij,njhw->nihw", transform_matrix, linear_rgb)

        # Normalize by D65 white point
        xyz_ref = torch.tensor([0.95047, 1.0, 1.08883], dtype=xyz.dtype, device=xyz.device).view(1, 3, 1, 1)
        xyz_norm = xyz / xyz_ref

        # XYZ to LAB conversion
        mask = xyz_norm > 0.008856
        f_xyz = torch.where(mask, torch.pow(TorchBackendBase._pow_input_torch(xyz_norm, mask), 1.0 / 3.0), 7.787 * xyz_norm + 16.0 / 116.0)

        # Compute L, a, b channels vectorized (avoid separate slicing and concatenation)
        # f_xyz shape: (N, 3, H, W)
        f_x = f_xyz[:, 0:1, :, :]  # (N, 1, H, W)
        f_y = f_xyz[:, 1:2, :, :]  # (N, 1, H, W)
        f_z = f_xyz[:, 2:3, :, :]  # (N, 1, H, W)

        # Compute all channels at once
        L = (116.0 * f_y - 16.0) * 2.55
        a = 500.0 * (f_x - f_y) + 128.0
        b = 200.0 * (f_y - f_z) + 128.0

        lab = torch.cat([L, a, b], dim=1)

        if needs_permute:
            lab = lab.permute(0, 2, 3, 1)

        return lab

    @staticmethod
    def lab_to_rgb_torch(lab: torch.Tensor, channel_axis: int = 1) -> torch.Tensor:
        if channel_axis == -1 or (channel_axis == 3 and lab.ndim == 4):
            lab = lab.permute(0, 3, 1, 2)
            needs_permute = True
        else:
            needs_permute = False

        L = lab[:, 0:1, :, :] / 2.55
        a = lab[:, 1:2, :, :] - 128.0
        b = lab[:, 2:3, :, :] - 128.0

        fy = (L + 16.0) / 116.0
        fx = a / 500.0 + fy
        fz = fy - b / 200.0

        def f_inv(t):
            mask = t > 0.2068966
            return torch.where(mask, t**3, (t - 16.0 / 116.0) / 7.787)

        xyz_norm = torch.cat([f_inv(fx), f_inv(fy), f_inv(fz)], dim=1)

        xyz_ref = torch.tensor([0.95047, 1.0, 1.08883], dtype=xyz_norm.dtype, device=xyz_norm.device)
        xyz_ref = xyz_ref.view(1, 3, 1, 1)

        xyz = xyz_norm * xyz_ref

        transform_matrix = torch.tensor([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]], dtype=xyz.dtype, device=xyz.device)

        linear_rgb = torch.einsum("ij,njhw->nihw", transform_matrix, xyz)

        mask = linear_rgb > 0.0031308
        rgb = torch.where(mask, 1.055 * torch.pow(TorchBackendBase._pow_input_torch(linear_rgb, mask), 1.0 / 2.4) - 0.055, 12.92 * linear_rgb)

        rgb = torch.clamp(rgb, 0.0, 1.0)

        if needs_permute:
            rgb = rgb.permute(0, 2, 3, 1)

        return rgb

    @staticmethod
    def normalize_to_float_torch(images: torch.Tensor) -> torch.Tensor:
        """Convert images to float in ``[0, 1]``.

        ``uint8`` is treated as ``[0, 255]``. Floating tensors are assumed already
        in ``[0, 1]`` — do not use ``max()>1`` (ColorJitter can push unit floats
        above 1 and would silently mis-scale the batch).
        """
        if images.dtype == torch.uint8:
            return images.float() / 255.0
        return images.float()

    def images_to_uint8_torch(self, images: torch.Tensor) -> tuple[torch.Tensor, bool]:
        if images.dtype == torch.uint8:
            return images, False
        # Float is assumed [0, 1].
        images_uint8 = (images.float() * 255.0).clamp(0, 255).to(torch.uint8)
        return images_uint8, True

    def preserve_dtype_torch(self, result: torch.Tensor, original_dtype: torch.dtype, was_uint8_or_high_range: bool = False, result_in_0_255_range: bool = False, round_uint8: bool = False) -> torch.Tensor:
        # If result is in [0, 1] range but we need [0, 255], scale it
        if not result_in_0_255_range and (original_dtype == torch.uint8 or was_uint8_or_high_range):
            result = (result * 255.0).clamp(0, 255)
        elif result_in_0_255_range:
            # Result is already in [0, 255], just clamp
            result = result.clamp(0, 255)

        # To the nearest level: the cast alone truncates, which lowers the output by half a level on average
        if round_uint8 and original_dtype == torch.uint8:
            result = result.round()

        # Convert to original dtype
        return result.to(original_dtype)

    @staticmethod
    def keep_constant_tiles_torch(images: torch.Tensor, result: torch.Tensor, full_scale: float, keep_pixels: torch.Tensor | None = None) -> torch.Tensor:
        """Put single-colour tiles of NCHW ``images`` into ``result`` unchanged.

        Such a tile has no spread to normalize, so what is computed for it depends
        on float rounding, which differs between backends and devices.
        ``full_scale`` is the value of white in ``result`` for float ``images``.
        ``keep_pixels`` is an (N, H, W) mask of further pixels to take from ``images``.
        """
        first = images[:, :, :1, :1]
        # A tile of NaN or inf is not passed through: it is left as computed.
        varied = (images != first).flatten(1).any(dim=1) | ~first.isfinite().flatten(1).all(dim=1)
        tiles = images
        if images.dtype != torch.uint8:
            # At least float32: not every torch version can clamp float16 on CPU.
            tiles = (images.to(torch.promote_types(images.dtype, torch.float32)) * full_scale).clamp(0, full_scale)
        computed = varied[:, None, None]
        if keep_pixels is not None:
            computed = computed & ~keep_pixels
        # The first tensor sets the memory layout of the output: ``images`` is usually contiguous, ``result`` not always.
        return torch.where(~computed[:, None], tiles.to(result.dtype), result)


class HistogramMatchingTorch(TorchBackendBase):
    def __init__(self, device: str | torch.device | None = None, channel_axis: int = 1):
        super().__init__(device)
        self.channel_axis = channel_axis

    @staticmethod
    def _bincount_256_torch(values: torch.Tensor) -> torch.Tensor:
        """256-bin counts of ``uint8`` values, on their device.

        Counted on the CPU for MPS: before torch 2.16 the MPS ``bincount`` slows down
        as more pixels share a bin, and takes seconds on a single-colour background.
        """
        if values.device.type == "mps":
            return torch.bincount(values.cpu(), minlength=256).to(values.device)
        return torch.bincount(values, minlength=256)

    def compute_histogram_256_torch(self, channel: torch.Tensor) -> torch.Tensor:
        counts = self._bincount_256_torch(channel).float()
        return counts / (counts.sum() + 1e-8)

    @staticmethod
    def compute_image_histograms_256_torch(values: torch.Tensor) -> torch.Tensor:
        """Counts of 0 to 255 in every row of the int64 tensor ``values`` (N, M), as float (N, 256)."""
        n = values.shape[0]
        if values.device.type == "cuda":
            # Atomic adds are slow on CUDA: one bincount, with the values of row n in the bins 256 n to 256 n + 255.
            offsets = 256 * torch.arange(n, device=values.device).view(n, 1)
            return torch.bincount((values + offsets).view(-1), minlength=256 * n).view(n, 256).float()
        device = values.device
        if device.type == "mps" and torch.__version__ < (2, 13):
            # The MPS scatter_add_ of these versions slows down as more pixels share a bin: hundreds of
            # milliseconds for a batch of tiles, seconds for a single-colour background. Count on the CPU.
            values = values.cpu()
        counts = torch.zeros((n, 256), dtype=torch.int32, device=values.device)
        return counts.scatter_add_(1, values, torch.ones_like(values, dtype=torch.int32)).float().to(device)

    def compute_reference_histograms_torch(self, images: torch.Tensor) -> tuple[list, list, list, torch.Tensor]:
        # Normalize to channels-first format for processing
        images_normalized, _ = self._normalize_to_channels_first_torch(images)
        images_uint8, _ = self.images_to_uint8_torch(images_normalized)
        images_uint8 = images_uint8.to(self.device)

        _N, C, _H, _W = images_uint8.shape

        ref_vals = []
        ref_cdf = []
        ref_histograms_256 = []

        for c in range(C):
            channel = images_uint8[:, c, :, :]
            flat_channel = channel.reshape(-1)

            hist_256 = self.compute_histogram_256_torch(flat_channel)
            ref_histograms_256.append(hist_256)

            counts = self._bincount_256_torch(flat_channel).float()
            nonzero_idx = torch.nonzero(counts, as_tuple=False).squeeze(-1)
            if len(nonzero_idx) > 0:
                vals = nonzero_idx.float()
                cnts = counts[nonzero_idx]
                cdf = torch.cumsum(cnts, dim=0)
                total = cdf[-1]
                cdf = cdf / (total + 1e-8)
            else:
                vals = torch.arange(256, dtype=torch.float32, device=self.device)
                cdf = torch.zeros(256, dtype=torch.float32, device=self.device)

            ref_vals.append(vals)
            ref_cdf.append(cdf)

        reference_histogram = ref_cdf[0]

        return ref_vals, ref_cdf, ref_histograms_256, reference_histogram

    def _normalize_to_channels_first_torch(self, images: torch.Tensor) -> tuple[torch.Tensor, bool]:
        if self.channel_axis == -1 or (self.channel_axis == 3 and images.ndim == 4):
            # Channels-last format (N, H, W, C) -> (N, C, H, W)
            return images.permute(0, 3, 1, 2), True
        # Already channels-first (N, C, H, W)
        return images, False

    def _restore_format_torch(self, images: torch.Tensor, needs_permute: bool) -> torch.Tensor:
        if needs_permute:
            # Convert back to channels-last (N, C, H, W) -> (N, H, W, C)
            return images.permute(0, 2, 3, 1)
        return images

    def transform(self, images: torch.Tensor, reference_histogram: torch.Tensor | list) -> torch.Tensor:
        # Normalize to channels-first format for processing
        images_normalized, needs_permute = self._normalize_to_channels_first_torch(images)
        images_normalized = images_normalized.to(self.device)

        if isinstance(reference_histogram, list):
            per_channel_histograms = [h.to(self.device) for h in reference_histogram]
        else:
            reference_histogram = reference_histogram.to(self.device)
            per_channel_histograms = None

        original_dtype = images_normalized.dtype
        was_uint8_or_high_range = images_normalized.dtype == torch.uint8

        images_uint8, needs_scale_back = self.images_to_uint8_torch(images_normalized)

        N, C, H, W = images_uint8.shape
        matched_channels = []

        # Pre-compute reference values (same for all channels if using single reference histogram)
        ref_values = torch.arange(256, dtype=torch.float32, device=self.device)

        # Pre-compute reference CDFs for all channels if per-channel histograms provided
        precomputed_ref_cdfs = None
        precomputed_ref_cdf = None
        if per_channel_histograms is not None:
            precomputed_ref_cdfs = []
            for ref_hist in per_channel_histograms:
                ref_hist_norm = ref_hist.float() / (ref_hist.float().sum() + 1e-8)
                precomputed_ref_cdfs.append(torch.cumsum(ref_hist_norm, dim=0))
        elif reference_histogram.ndim == 1 and len(reference_histogram) == 256:
            ref_hist_norm = reference_histogram.float() / (reference_histogram.float().sum() + 1e-8)
            precomputed_ref_cdf = torch.cumsum(ref_hist_norm, dim=0)

        # Every image has its own source histogram and lookup table, so that its output does not depend on the rest of
        # the batch
        for c in range(C):
            flat_channel = images_uint8[:, c, :, :].reshape(N, H * W).long()

            # Build source histograms (N, 256) for all 256 values (much faster than unique)
            source_hist_counts = self.compute_image_histograms_256_torch(flat_channel)
            source_hist = source_hist_counts / (H * W + 1e-8)
            source_cdf = torch.cumsum(source_hist, dim=1)

            # Get reference quantiles for this channel
            if precomputed_ref_cdfs is not None and c < len(precomputed_ref_cdfs):
                ref_quantiles = precomputed_ref_cdfs[c]
            elif precomputed_ref_cdf is not None:
                ref_quantiles = precomputed_ref_cdf
            else:
                # Fallback: compute on the fly (shouldn't happen with proper input)
                if per_channel_histograms is not None and c < len(per_channel_histograms):
                    ref_hist = per_channel_histograms[c].float()
                    ref_hist = ref_hist / (ref_hist.sum() + 1e-8)
                    ref_quantiles = torch.cumsum(ref_hist, dim=0)
                else:
                    ref_hist = reference_histogram.float()
                    ref_hist = ref_hist / (ref_hist.sum() + 1e-8)
                    ref_quantiles = torch.cumsum(ref_hist, dim=0)

            # Build lookup table: for each of 256 possible source values, find matched value
            # Vectorized matching: process all source quantiles at once
            ref_quantiles_min = ref_quantiles[0]
            ref_quantiles_max = ref_quantiles[-1]

            # Largest value present in the source and in the reference. Read from the histograms,
            # not the CDFs: float sums round and torch.cumsum is not monotone on every device.
            channel_ref_hist = per_channel_histograms[c] if per_channel_histograms is not None else reference_histogram
            source_max = torch.where(source_hist_counts > 0, ref_values, 0.0).amax(dim=1, keepdim=True)
            ref_max = torch.where(channel_ref_hist > 0, ref_values, 0.0).amax()

            # Vectorized searchsorted for all quantiles at once
            indices = torch.searchsorted(ref_quantiles, source_cdf, right=False)
            indices = torch.clamp(indices, 1, len(ref_quantiles) - 1)

            # Vectorized interpolation
            quantile_left = ref_quantiles[indices - 1]
            quantile_right = ref_quantiles[indices]

            # Handle edge cases: values <= min or >= max
            below_min = source_cdf <= ref_quantiles_min
            above_max = (source_cdf >= ref_quantiles_max) | (ref_values >= source_max)

            # Compute alpha for interpolation (avoid division by zero)
            quantile_diff = quantile_right - quantile_left
            alpha = torch.where(quantile_diff > 1e-10, (source_cdf - quantile_left) / quantile_diff, torch.zeros_like(source_cdf))

            # Interpolate values to build lookup table
            lookup_table = ref_values[indices - 1] + alpha * (ref_values[indices] - ref_values[indices - 1])

            # Apply edge case handling
            lookup_table = torch.where(below_min, ref_values[0], lookup_table)
            lookup_table = torch.where(above_max, ref_max, lookup_table)
            # A non-monotone CDF can interpolate into the empty bins above ref_max.
            lookup_table = torch.minimum(lookup_table.clamp(0, 255), ref_max)

            # Direct lookup: map all pixels at once, each image with its own lookup table
            matched_channel = torch.gather(lookup_table, 1, flat_channel).reshape(N, H, W)
            matched_channels.append(matched_channel)

        matched = torch.stack(matched_channels, dim=1)

        if needs_scale_back:
            matched = matched / 255.0
            result_in_0_255_range = False
        else:
            result_in_0_255_range = True

        matched = matched.clamp(0.0, 1.0 if needs_scale_back else 255.0)

        matched = self.preserve_dtype_torch(matched, original_dtype, was_uint8_or_high_range, result_in_0_255_range)

        # Restore to original format
        return self._restore_format_torch(matched, needs_permute)


class ReinhardTorch(TorchBackendBase):
    def __init__(self, device: str | torch.device | None = None):
        super().__init__(device)

    def compute_reference_mean_std_torch(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        images = images.to(self.device, non_blocking=True)
        original_dtype = images.dtype
        was_uint8 = original_dtype == torch.uint8

        # uint8 → [0,1]; float is assumed already [0,1] (no max()>1 heuristic).
        images_float = images.float() / 255.0 if was_uint8 else images.float()

        lab = self.rgb_to_lab_torch(images_float, channel_axis=1)

        # Compute mean and std for all channels at once (vectorized)
        # Shape: (3,) - one value per channel
        reference_mean = lab.mean(dim=(0, 2, 3))
        reference_std = lab.std(dim=(0, 2, 3))

        return reference_mean, reference_std

    def transform(self, images: torch.Tensor, reference_mean: torch.Tensor, reference_std: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device, non_blocking=True)
        original_dtype = images.dtype
        was_uint8 = original_dtype == torch.uint8

        # uint8 → [0,1]; float is assumed already [0,1] (no max()>1 heuristic).
        if was_uint8:
            images_float = images.float() / 255.0
            was_uint8_or_high_range = True
        else:
            images_float = images.float()
            was_uint8_or_high_range = False

        # Prepare reference tensors (avoid redundant device transfers)
        reference_mean = reference_mean.view(1, 3, 1, 1).to(self.device, non_blocking=True) if reference_mean.ndim == 1 else reference_mean.to(self.device, non_blocking=True)
        reference_std = reference_std.view(1, 3, 1, 1).to(self.device, non_blocking=True) if reference_std.ndim == 1 else reference_std.to(self.device, non_blocking=True)

        lab = self.rgb_to_lab_torch(images_float, channel_axis=1)

        # Mean and std of every image on its own, so that its output does not depend on the rest of the batch
        lab_mean = lab.mean(dim=(2, 3), keepdim=True)
        lab_std = lab.std(dim=(2, 3), keepdim=True)

        # Vectorized normalization across all channels
        lab_normalized = ((lab - lab_mean) / (lab_std + 1e-8)) * reference_std + reference_mean

        rgb_normalized = self.lab_to_rgb_torch(lab_normalized, channel_axis=1)

        rgb_normalized = torch.clamp(rgb_normalized, 0.0, 1.0)

        result = self.preserve_dtype_torch(rgb_normalized, original_dtype, was_uint8_or_high_range, result_in_0_255_range=False, round_uint8=True)
        return self.keep_constant_tiles_torch(images, result, full_scale=1.0)


class MacenkoTorch(TorchBackendBase):
    # On MPS, tiles with fewer pixels than this are transformed on the CPU. Each tile needs
    # several round trips to the device (data-dependent indexing, CPU linear algebra), which
    # for small tiles cost more time than the GPU saves on the pixels.
    _MPS_MIN_PIXELS = 1024 * 1024
    # The most pixels the CUDA path normalizes at once (32 tiles of 256 x 256), which bounds its temporary memory.
    _PIXELS_PER_CHUNK = 2**21

    def __init__(self, device: str | torch.device | None = None):
        super().__init__(device)

    @staticmethod
    def _at_most_two_colours(images: torch.Tensor) -> torch.Tensor:
        """One bool per tile, True if it has at most two colours."""
        pixels = images.detach().flatten(2)
        different = (pixels != pixels[:, :, :1]).any(dim=1)
        # On a tile of a single colour, argmax picks the first pixel again.
        index = different.to(torch.uint8).argmax(dim=1)
        second = pixels.gather(2, index[:, None, None].expand(-1, 3, 1))
        return ~(different & (pixels != second).any(dim=1)).any(dim=1)

    @staticmethod
    def blank_tile_pixels_torch(images: torch.Tensor) -> torch.Tensor:
        """(N, H, W) mask of the finite pixels of the NCHW tiles that have no stain to normalize.

        A pixel is stained if its optical density is at least beta = 0.15 in some
        channel. Each stain is scaled by the 99th percentile of its concentration,
        so with fewer than 1 % of stained pixels that percentile is background and
        the scaling turns background noise into colour.
        """
        # -log((value + 1) / Io) >= beta up to this value, with value on the [0, 255] scale.
        limit = 240.0 * math.exp(-0.15) - 1.0
        if images.is_floating_point():
            limit /= 255.0
        finite = images.isfinite().all(dim=1)
        stained = (images.amin(dim=1) <= limit) & finite
        blank = 100 * stained.sum(dim=(1, 2)) < finite.sum(dim=(1, 2))
        return blank[:, None, None] & finite

    @staticmethod
    def _percentile_rank(count: int, q: float) -> int:
        """1-based rank of the ``q``-th percentile among ``count`` values."""
        return 1 + round(0.01 * float(q) * (count - 1))

    @staticmethod
    def _percentile_torch(t: torch.Tensor, q: float) -> float:
        k = MacenkoTorch._percentile_rank(t.numel(), q)
        if t.device.type == "cpu":
            return t.view(-1).kthvalue(k).values.item()
        # Same value. kthvalue has no deterministic implementation on CUDA and MPS, and sort is faster on large CUDA tensors.
        return t.view(-1).sort().values[k - 1].item()

    @staticmethod
    def _eigh_torch(cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # CPU eigh: required for MPS, and matches torchstain when CUDA eigh is unstable.
        if cov.device.type == "cpu":
            return torch.linalg.eigh(cov)
        eigvals, eigvecs = torch.linalg.eigh(cov.cpu())
        return eigvals.to(cov.device), eigvecs.to(cov.device)

    @staticmethod
    def _lstsq_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # CPU lstsq for torchstain parity (CUDA gels can diverge on the same HE/OD).
        if a.device.type == "cpu" and b.device.type == "cpu":
            return torch.linalg.lstsq(a, b, rcond=None)[0]
        device = a.device
        return torch.linalg.lstsq(a.cpu(), b.cpu(), rcond=None)[0].to(device)

    @staticmethod
    def _cov_torch(od_filtered: torch.Tensor) -> torch.Tensor:
        """3x3 OD covariance in float32 on CPU.

        Near-degenerate Macenko spectra amplify CUDA float32 reduction noise into
        stain-plane flips. Forming cov on CPU matches torchstain; callers keep the
        large GEMMs (That / recon) on the original device.
        """
        x = od_filtered if od_filtered.device.type == "cpu" else od_filtered.cpu()
        x_t = x.T
        centered = x_t - x_t.mean(dim=1, keepdim=True)
        n = x.shape[0]
        if n <= 1:
            return torch.zeros((3, 3), dtype=x.dtype)
        return torch.matmul(centered, centered.T) / (n - 1)

    def _process_single_image_torch(self, od: torch.Tensor, stain_matrix: torch.Tensor, target_max_conc: torch.Tensor, beta: float, alpha: float, Io: float, H: int, W: int) -> torch.Tensor:
        # Reshape to (H*W, 3)
        od_reshaped = od.permute(1, 2, 0).reshape(-1, 3)

        # Filter by minimum OD
        od_min = od_reshaped.min(dim=1)[0]
        mask = od_min >= beta
        od_filtered = od_reshaped[mask]

        # Early exit if too few pixels (safety check)
        if od_filtered.shape[0] < 3:
            od_filtered = od_reshaped

        # CPU float32 cov + eigh; eigenvectors return to od.device for the rest.
        cov = self._cov_torch(od_filtered)
        _, eigvecs = self._eigh_torch(cov)
        eigvecs = eigvecs[:, [1, 2]].to(od.device)

        That = torch.matmul(od_filtered, eigvecs)
        phi = torch.atan2(That[:, 1], That[:, 0])

        # Compute percentiles
        min_phi = self._percentile_torch(phi, alpha)
        max_phi = self._percentile_torch(phi, 100 - alpha)

        # Pre-compute cos/sin values
        min_phi_t = torch.tensor(min_phi, dtype=torch.float32, device=od.device)
        max_phi_t = torch.tensor(max_phi, dtype=torch.float32, device=od.device)
        cos_min = torch.cos(min_phi_t)
        sin_min = torch.sin(min_phi_t)
        cos_max = torch.cos(max_phi_t)
        sin_max = torch.sin(max_phi_t)

        # Stack once
        angle_min = torch.stack((cos_min, sin_min))
        angle_max = torch.stack((cos_max, sin_max))

        vMin = torch.matmul(eigvecs, angle_min).unsqueeze(1)
        vMax = torch.matmul(eigvecs, angle_max).unsqueeze(1)

        HE_source = torch.where(vMin[0] > vMax[0], torch.cat((vMin, vMax), dim=1), torch.cat((vMax, vMin), dim=1))

        # Reshape OD for concentration computation
        od_all = od.reshape(3, -1)

        concentrations = self._lstsq_torch(HE_source, od_all)

        # Compute max concentrations
        max_conc_0 = self._percentile_torch(concentrations[0, :], 99)
        max_conc_1 = self._percentile_torch(concentrations[1, :], 99)
        max_conc = torch.stack([torch.tensor(max_conc_0, dtype=torch.float32, device=od.device), torch.tensor(max_conc_1, dtype=torch.float32, device=od.device)])

        # Normalize concentrations
        norm_factor = target_max_conc / max_conc
        concentrations_norm = concentrations * norm_factor.unsqueeze(-1)

        od_recon = torch.matmul(stain_matrix, concentrations_norm)

        # Convert back to RGB
        rgb_recon = Io * torch.exp(-od_recon)
        rgb_recon = torch.clamp(rgb_recon, 0, 255)

        return rgb_recon.reshape(3, H, W)

    @staticmethod
    def _apply_matrices_torch(matrices: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
        """``matmul`` of matrices (N, K, C) and pixels (N, C, M), one elementwise op per channel.

        ``matmul`` itself is several times slower on CUDA for a few rows and many pixels.
        """
        result = matrices[:, :, :1] * pixels[:, :1]
        for c in range(1, pixels.shape[1]):
            result = torch.addcmul(result, matrices[:, :, c : c + 1], pixels[:, c : c + 1])
        return result

    @staticmethod
    def _ranked_values_torch(values: torch.Tensor, ranks: list[int], largest: bool) -> torch.Tensor:
        """The ``ranks[n]``-th smallest (or largest) value of row ``n``, from one ``topk`` for all rows."""
        top = values.topk(max(ranks), dim=1, largest=largest).values
        return top.gather(1, torch.tensor(ranks, device=values.device)[:, None] - 1)[:, 0]

    def _process_batch_torch(self, od: torch.Tensor, blank: list[bool], stain_matrix: torch.Tensor, target_max_conc: torch.Tensor, beta: float, alpha: float, Io: float) -> tuple[torch.Tensor, list[int]]:
        """``_process_single_image_torch`` for finite images ``od`` of shape (N, 3, M) together, without gradients.

        Used on CUDA, where one call per image waits for the device at every step and solves for the
        concentrations on the CPU. ``blank`` marks the images that are returned unchanged, so their result
        is not used.

        Returns the images as (N, 3, M) and the indices of those to process one at a time instead:
        fewer than 3 pixels above beta, or stain vectors so close that rounding decides the result.
        """
        M = od.shape[2]
        mask = od.amin(dim=1) >= beta

        # The covariance is computed as in _process_single_image_torch: float32 on the CPU, one image at a time,
        # from its pixels above beta. Summed another way, the result of a near-degenerate image changes.
        filtered = [(image.T[:0] if skip else image.T[keep]).cpu() for image, keep, skip in zip(od, mask, blank, strict=True)]
        sizes = [len(pixels) if len(pixels) >= 3 else 0 for pixels in filtered]
        # Explicit dtype and device: torch.set_default_dtype and torch.set_default_device must not change them.
        identity = torch.eye(3, dtype=od.dtype, device="cpu")
        _, eigvecs = self._eigh_torch(torch.stack([self._cov_torch(pixels) if size else identity for pixels, size in zip(filtered, sizes, strict=True)]))
        eigvecs = eigvecs[:, :, [1, 2]].to(od.device)

        That = self._apply_matrices_torch(eigvecs.transpose(1, 2), od)
        # Detached, here and below: the percentiles are constants in forward-mode autograd too.
        phi = torch.atan2(That[:, 1], That[:, 0]).detach()

        # Percentiles of phi over the pixels above beta. The others are moved past the end that is not read.
        # An image without a covariance uses all pixels, which keeps the arithmetic finite.
        mask |= torch.tensor([not size for size in sizes], device=od.device)[:, None]
        counts = [size or M for size in sizes]
        min_phi = self._ranked_values_torch(torch.where(mask, phi, float("inf")), [self._percentile_rank(count, alpha) for count in counts], largest=False)
        max_phi = self._ranked_values_torch(torch.where(mask, phi, float("-inf")), [count - self._percentile_rank(count, 100 - alpha) + 1 for count in counts], largest=True)

        vMin = torch.matmul(eigvecs, torch.stack((torch.cos(min_phi), torch.sin(min_phi)), dim=1)[:, :, None])
        vMax = torch.matmul(eigvecs, torch.stack((torch.cos(max_phi), torch.sin(max_phi)), dim=1)[:, :, None])
        HE_source = torch.where(vMin[:, :1] > vMax[:, :1], torch.cat((vMin, vMax), dim=2), torch.cat((vMax, vMin), dim=2)).cpu()

        # lstsq is linear in its right-hand side, so solving for the identity on the CPU gives the 2 x 3 matrix that
        # takes OD to concentrations. One call per image: in torch 2.9, batched gelsy is wrong for some rank-deficient ones.
        solvers = torch.stack([self._lstsq_torch(he, identity) for he in HE_source]).to(od.device)
        concentrations = self._apply_matrices_torch(solvers, od)

        # 99th percentile of each concentration over all pixels, counted from the top.
        max_conc = concentrations.detach().topk(M - self._percentile_rank(M, 99) + 1, dim=2).values[:, :, -1]

        od_recon = torch.matmul(stain_matrix, concentrations * (target_max_conc / max_conc)[:, :, None])

        # Rounding decides the result where the two stain vectors are nearly parallel (condition number above 100)
        # or have nearly the same red component, which is what orders them.
        cosine = (HE_source[:, :, 0] * HE_source[:, :, 1]).sum(dim=1).abs()
        clear = (cosine <= 0.9998) & ((HE_source[:, 0, 0] - HE_source[:, 0, 1]).abs() >= 1e-3)
        redo = [n for n, (size, skip, ok) in enumerate(zip(sizes, blank, clear.tolist(), strict=True)) if not skip and not (size and ok)]

        # Convert back to RGB
        return torch.clamp(Io * torch.exp(-od_recon), 0, 255), redo

    def compute_reference_stain_matrix_torch(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        images_float = self.normalize_to_float_torch(images)
        # Fit on CPU float32 so HE / maxC match torchstain (same cov constraint as transform).
        images_float = images_float.to("cpu")

        if images_float.dim() != 4 or images_float.shape[1] != 3:
            raise ValueError(f"Macenko fit expects NCHW with C=3, got shape {tuple(images_float.shape)}")

        _N, _C, _H, _W = images_float.shape

        Io = 240.0
        # Vectorize: process all images at once. Negative values are clamped to 0, below -1/255 the log is not finite.
        od = -torch.log((images_float.clamp(min=0) * 255.0 + 1.0) / Io)
        # Reshape to (N, 3, H*W) then combine: (3, N*H*W)
        od_combined = od.permute(1, 0, 2, 3).reshape(3, -1)

        # Leave NaN and inf pixels out of the fit.
        finite = torch.isfinite(od_combined).all(dim=0)
        if not finite.all():
            od_combined = od_combined[:, finite]
            if od_combined.shape[1] < 3:
                raise ValueError(f"Macenko needs at least 3 finite pixels to fit, got {od_combined.shape[1]}")

        # Transpose once: (N*H*W, 3)
        od_combined_T = od_combined.T

        # With fewer stained pixels the 99th percentile of the concentrations is background.
        num_stained = int((od_combined_T.max(dim=1)[0] >= 0.15).sum())
        if 100 * num_stained < od_combined_T.shape[0]:
            raise ValueError(f"Macenko cannot fit a reference without stain: at least 1 % of its pixels need an optical density of 0.15 or more in some channel, got {num_stained} of {od_combined_T.shape[0]}")

        # Filter by minimum OD
        od_min = od_combined_T.min(dim=1)[0]
        mask = od_min >= 0.15
        od_for_cov = od_combined_T[mask]  # (num_pixels, 3)
        if od_for_cov.shape[0] < 3:
            raise ValueError(f"Macenko needs at least 3 pixels with an optical density of 0.15 or more in all channels to fit, got {od_for_cov.shape[0]}")

        cov = self._cov_torch(od_for_cov)

        _eigvals, eigvecs = self._eigh_torch(cov)

        stain_vectors = eigvecs[:, [1, 2]]

        That = torch.matmul(od_for_cov, stain_vectors)

        phi = torch.atan2(That[:, 1], That[:, 0])

        alpha = 1.0
        min_phi = self._percentile_torch(phi, alpha)
        max_phi = self._percentile_torch(phi, 100 - alpha)

        device = stain_vectors.device
        # Match the stain vectors' dtype: torch.tensor() of a Python float follows
        # the default dtype, which is float64 after torch.set_default_dtype(torch.float64).
        cos_min = torch.cos(torch.tensor(min_phi, dtype=stain_vectors.dtype, device=device))
        sin_min = torch.sin(torch.tensor(min_phi, dtype=stain_vectors.dtype, device=device))
        cos_max = torch.cos(torch.tensor(max_phi, dtype=stain_vectors.dtype, device=device))
        sin_max = torch.sin(torch.tensor(max_phi, dtype=stain_vectors.dtype, device=device))

        vMin = torch.matmul(stain_vectors, torch.stack((cos_min, sin_min))).unsqueeze(1)
        vMax = torch.matmul(stain_vectors, torch.stack((cos_max, sin_max))).unsqueeze(1)

        HE = torch.where(vMin[0] > vMax[0], torch.cat((vMin, vMax), dim=1), torch.cat((vMax, vMin), dim=1))

        stain_matrix = HE

        concentrations = self._lstsq_torch(HE, od_combined)

        max_conc = torch.tensor([self._percentile_torch(concentrations[0, :], 99), self._percentile_torch(concentrations[1, :], 99)], dtype=torch.float32)

        out_device = torch.device(self.device) if not isinstance(self.device, torch.device) else self.device
        return stain_matrix.to(out_device), max_conc.to(out_device)

    def transform(self, images: torch.Tensor, stain_matrix: torch.Tensor, target_max_conc: torch.Tensor) -> torch.Tensor:
        if self.device.type == "mps" and images.ndim == 4 and images.shape[2] * images.shape[3] < self._MPS_MIN_PIXELS:
            # Same output as with device="cpu". Plain .cpu(): a non-blocking copy from MPS can be read before it is done.
            return MacenkoTorch("cpu").transform(images.cpu(), stain_matrix.cpu(), target_max_conc.cpu()).to(self.device)

        images = images.to(self.device, non_blocking=True)
        stain_matrix = stain_matrix.to(self.device, non_blocking=True)
        target_max_conc = target_max_conc.to(self.device, non_blocking=True)

        original_dtype = images.dtype
        was_uint8_or_high_range = images.dtype == torch.uint8

        images_float = self.normalize_to_float_torch(images)

        if stain_matrix.shape != (3, 2):
            raise ValueError(f"stain_matrix must have shape (3, 2), got {stain_matrix.shape}")

        if images_float.dim() != 4:
            raise ValueError(f"Macenko expects NCHW images, got shape {tuple(images_float.shape)}")
        N, C, H, W = images_float.shape
        if C != 3:
            raise ValueError(f"Macenko expects 3 channels in dim 1 (NCHW), got C={C} with shape {tuple(images_float.shape)}")

        # Pre-compute constants
        Io = 240.0
        beta = 0.15
        alpha = 1.0

        # Flatten target_max_conc once
        if target_max_conc.ndim > 1:
            target_max_conc = target_max_conc.flatten()

        # Vectorize OD computation for all images at once (negative values clamped as in fit)
        od_all_images = -torch.log((images_float.clamp(min=0) * 255.0 + 1.0) / Io)  # (N, 3, H, W)

        # Pre-allocate output tensor
        normalized = torch.empty((N, C, H, W), dtype=torch.float32, device=self.device)

        # False where an image has a NaN or inf pixel. Read once, so the batch waits for the device once.
        finite_mask = torch.isfinite(od_all_images).flatten(1).all(dim=1)

        # One or two colours do not determine a stain plane. Even if we discard the
        # result, backpropagating through eigh can give NaN gradients.
        low_colour = finite_mask & self._at_most_two_colours(images)
        keep_pixels = self.blank_tile_pixels_torch(images) | low_colour[:, None, None]
        finite_images, skip = torch.stack((finite_mask, keep_pixels.flatten(1).any(dim=1))).tolist()

        # With gradients, the images are processed one at a time.
        needs_grad = torch.is_grad_enabled() and (od_all_images.requires_grad or stain_matrix.requires_grad or target_max_conc.requires_grad)

        if od_all_images.device.type == "cuda" and H * W >= 3 and all(finite_images) and not needs_grad:
            # All images together, in chunks.
            chunk = max(1, self._PIXELS_PER_CHUNK // (H * W))
            for start in range(0, N, chunk):
                od = od_all_images[start : start + chunk]
                result, redo = self._process_batch_torch(od.flatten(2), skip[start : start + chunk], stain_matrix, target_max_conc, beta, alpha, Io)
                normalized[start : start + chunk] = result.reshape(-1, 3, H, W)
                for n in redo:
                    normalized[start + n] = self._process_single_image_torch(od[n], stain_matrix, target_max_conc, beta, alpha, Io, H, W)
        else:
            # Process each image - loop is necessary due to variable filtered pixel counts
            for n in range(N):
                od = od_all_images[n]  # (3, H, W)
                if finite_images[n] and skip[n]:
                    normalized[n] = 0  # Replaced by the original pixels below.
                    continue
                if finite_images[n]:
                    normalized[n] = self._process_single_image_torch(od, stain_matrix, target_max_conc, beta, alpha, Io, H, W)
                    continue
                # Normalize the finite pixels alone, as a K x 1 image. NaN and inf pixels stay NaN.
                finite = torch.isfinite(od).all(dim=0)  # (H, W)
                od = od[:, finite].unsqueeze(-1)
                K = od.shape[1]
                if K < 3:
                    raise ValueError(f"Macenko needs at least 3 finite pixels per image, image {n} has {K}")
                normalized[n] = float("nan")
                normalized[n][:, finite] = self._process_single_image_torch(od, stain_matrix, target_max_conc, beta, alpha, Io, K, 1).squeeze(-1)

        result = self.preserve_dtype_torch(normalized, original_dtype, was_uint8_or_high_range, result_in_0_255_range=True, round_uint8=True)
        return self.keep_constant_tiles_torch(images, result, full_scale=255.0, keep_pixels=keep_pixels)
