// Copyright (C) Rendeiro Group, CeMM Research Center for Molecular Medicine of the Austrian Academy of Sciences
// All rights reserved.
//
// This software is distributed under the terms of the GNU General Public License v3 (GPLv3).
// See the LICENSE file for details.

/*
 * Histogram matching CUDA kernel implementation.
 *
 * This file contains pure CUDA kernels for histogram matching stain normalization.
 * These kernels have no PyTorch dependencies and can be used by any CUDA interface.
 */

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256
// Histogram matching parameters
#define HM_NUM_BINS 256

// Kernel to convert input to uint8 (handles float input, scaling from [0,1] to [0,255])
__global__ void convert_to_uint8_kernel(const float* input, uint8_t* output, bool scale_from_01, int num_pixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_pixels) {
        float val = input[idx];
        if (scale_from_01) { val = val * 255.0f; }
        val         = fmaxf(0.0f, fminf(255.0f, val));
        output[idx] = (uint8_t) val;
    }
}

// Kernel to scale and clamp output
__global__ void scale_clamp_output_kernel(float* output, bool scale_to_01, bool convert_to_uint8, int num_pixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_pixels) {
        float val = output[idx];
        if (scale_to_01) {
            val = val / 255.0f;
            val = fmaxf(0.0f, fminf(1.0f, val));
        } else {
            val = fmaxf(0.0f, fminf(255.0f, val));
        }
        output[idx] = val;
    }
}

// The input of histogram matching is contiguous (N, C, H, W), so every channel of every image is a contiguous
// plane of H * W pixels, plane p = n * C + c. Each plane has its own histogram and lookup table, so that the
// output of an image does not depend on the rest of the batch.

// Build partial histograms for each plane.
// Grid: 1D, num_planes * blocks_per_plane
// partial_hist layout: [num_planes, blocks_per_plane, 256] (uint32)
__global__ void hm_partial_hist_kernel(const uint8_t* images_uint8, uint32_t* partial_hist, int pixels_per_plane, int blocks_per_plane) {
    const int plane_idx      = blockIdx.x / blocks_per_plane;
    const int block_in_plane = blockIdx.x % blocks_per_plane;
    const int plane_offset   = plane_idx * pixels_per_plane;

    __shared__ uint32_t hist_s[HM_NUM_BINS];
    for (int i = threadIdx.x; i < HM_NUM_BINS; i += blockDim.x) { hist_s[i] = 0; }
    __syncthreads();

    // Fixed tile size per block to control partial count and shared contention.
    // Each block covers a contiguous range of pixel indices within this plane.
    const int pixels_per_block = 4096;  // tuneable (16 pixels/thread at 256 threads)
    const int tile_start       = block_in_plane * pixels_per_block;
    const int tile_end         = min(tile_start + pixels_per_block, pixels_per_plane);

    for (int pixel_idx = tile_start + threadIdx.x; pixel_idx < tile_end; pixel_idx += blockDim.x) {
        const uint8_t v = images_uint8[plane_offset + pixel_idx];
        atomicAdd(&hist_s[v], 1u);
    }
    __syncthreads();

    // Store shared histogram into global partial buffer.
    // Indexing: (((plane * blocks_per_plane) + block) * 256 + bin)
    const int base = (plane_idx * blocks_per_plane + block_in_plane) * HM_NUM_BINS;
    for (int i = threadIdx.x; i < HM_NUM_BINS; i += blockDim.x) { partial_hist[base + i] = hist_s[i]; }
}

// Reduce partial histograms into final per-plane histogram.
// Grid: dim3(num_planes, 1, 1), block: 256 threads
// hist_out layout: [num_planes, 256] (uint32)
__global__ void hm_reduce_hist_kernel(const uint32_t* partial_hist, uint32_t* hist_out, int blocks_per_plane) {
    const int plane_idx = blockIdx.x;
    const int bin       = threadIdx.x;
    if (bin >= HM_NUM_BINS) return;

    uint32_t sum         = 0;
    const int base_plane = plane_idx * blocks_per_plane * HM_NUM_BINS;
    for (int b = 0; b < blocks_per_plane; ++b) { sum += partial_hist[base_plane + b * HM_NUM_BINS + bin]; }
    hist_out[plane_idx * HM_NUM_BINS + bin] = sum;
}

// Compute per-channel reference CDF from reference histogram.
// Supports:
// - per_channel_histograms=false: ref_hist is [256]
// - per_channel_histograms=true:  ref_hist is [C, 256]
// Output: ref_cdf [C, 256]
// Grid: dim3(C, 1, 1), block: 256 threads
__global__ void hm_ref_cdf_kernel(const float* ref_hist, float* ref_cdf, int C, bool per_channel_histograms) {
    const int channel_idx = blockIdx.x;
    const int bin         = threadIdx.x;

    // Shared buffer for the normalized histogram (float) and cdf (float).
    __shared__ float hist_s[HM_NUM_BINS];
    __shared__ float cdf_s[HM_NUM_BINS];
    __shared__ float sum_s;

    // Load histogram (or broadcast single histogram)
    if (bin < HM_NUM_BINS) {
        const int src_base = per_channel_histograms ? (channel_idx * HM_NUM_BINS) : 0;
        hist_s[bin]        = ref_hist[src_base + bin];
    }
    __syncthreads();

    if (bin == 0) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < HM_NUM_BINS; ++i) s += hist_s[i];
        sum_s = s;
    }
    __syncthreads();

    if (bin < HM_NUM_BINS) { hist_s[bin] = hist_s[bin] / (sum_s + 1e-8f); }
    __syncthreads();

    if (bin == 0) {
        float run = 0.0f;
#pragma unroll
        for (int i = 0; i < HM_NUM_BINS; ++i) {
            run += hist_s[i];
            cdf_s[i] = run;
        }
    }
    __syncthreads();

    if (bin < HM_NUM_BINS) { ref_cdf[channel_idx * HM_NUM_BINS + bin] = cdf_s[bin]; }
}

// Build LUT for each plane based on its source histogram and the reference CDF of its channel.
// Inputs:
// - hist_u32: [num_planes, 256] source histogram counts
// - ref_hist: [256] or [C, 256] reference histogram (see per_channel_histograms)
// - ref_cdf:  [C, 256] reference CDF
// Output:
// - lut:      [num_planes, 256] float mapping for each uint8 value
// Grid: dim3(num_planes, 1, 1), block: 256 threads
__global__ void hm_build_lut_kernel(const uint32_t* hist_u32, const float* ref_hist, const float* ref_cdf, float* lut, int C, int pixels_per_plane, bool per_channel_histograms) {
    const int plane_idx   = blockIdx.x;
    const int channel_idx = plane_idx % C;
    const int bin         = threadIdx.x;

    __shared__ float source_cdf_s[HM_NUM_BINS];
    __shared__ float ref_cdf_s[HM_NUM_BINS];
    __shared__ float ref_min_s;
    __shared__ float ref_max_s;
    __shared__ int source_top_s;  // largest value present in the source
    __shared__ int ref_top_s;     // largest value present in the reference

    // Load ref CDF to shared
    if (bin < HM_NUM_BINS) { ref_cdf_s[bin] = ref_cdf[channel_idx * HM_NUM_BINS + bin]; }
    __syncthreads();

    if (bin == 0) {
        ref_min_s = ref_cdf_s[0];
        ref_max_s = ref_cdf_s[HM_NUM_BINS - 1];
    }
    __syncthreads();

    // Compute source CDF (sequential in one thread; 256 bins only)
    if (bin == 0) {
        const float inv_total = 1.0f / (float) (pixels_per_plane + 1e-8f);
        float run             = 0.0f;
        const float* ref_row  = ref_hist + (per_channel_histograms ? (channel_idx * HM_NUM_BINS) : 0);
        int source_top        = 0;
        int ref_top           = 0;
#pragma unroll
        for (int i = 0; i < HM_NUM_BINS; ++i) {
            const uint32_t count = hist_u32[plane_idx * HM_NUM_BINS + i];
            run += (float) count * inv_total;
            source_cdf_s[i] = run;
            if (count > 0) source_top = i;
            if (ref_row[i] > 0.0f) ref_top = i;
        }
        source_top_s = source_top;
        ref_top_s    = ref_top;
    }
    __syncthreads();

    // Build LUT in parallel across bins (binary search in ref CDF)
    if (bin < HM_NUM_BINS) {
        const float source_q = source_cdf_s[bin];
        const float ref_min  = ref_min_s;
        const float ref_max  = ref_max_s;

        int left  = 0;
        int right = HM_NUM_BINS;
        while (left < right) {
            const int mid = (left + right) >> 1;
            if (ref_cdf_s[mid] < source_q)
                left = mid + 1;
            else
                right = mid;
        }

        int idx          = max(1, min(left, HM_NUM_BINS - 1));
        const float ql   = ref_cdf_s[idx - 1];
        const float qr   = ref_cdf_s[idx];
        const float diff = qr - ql;
        float alpha      = 0.0f;
        if (diff > 1e-10f) alpha = (source_q - ql) / diff;
        float matched = (float) (idx - 1) + alpha;

        if (source_q <= ref_min) matched = 0.0f;
        // Both largest values have quantile 1, so one maps onto the other, even when the float CDFs round below 1.
        if (source_q >= ref_max || bin >= source_top_s) matched = (float) ref_top_s;

        lut[plane_idx * HM_NUM_BINS + bin] = fmaxf(0.0f, fminf(255.0f, matched));
    }
}

// Apply to every pixel the LUT of its plane (NCHW contiguous).
// Grid: 1D over total pixels (N*C*H*W)
__global__ void hm_apply_lut_kernel(const uint8_t* images_uint8, float* output, const float* lut, int pixels_per_plane, int num_pixels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pixels) return;

    const int plane_idx = idx / pixels_per_plane;
    const uint8_t v     = images_uint8[idx];
    output[idx]         = lut[plane_idx * HM_NUM_BINS + (int) v];
}
