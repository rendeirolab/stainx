# Macenko

Macenko stain-matrix normalization. Low-level `normalize_to_0_1` defaults to
`False` (output ~`[0, 255]`). Prefer
[`StainNormalizerTransform`](transform.md) for training pipelines — that path
defaults Macenko to `[0, 1]`.
A tile of a single colour has no stain plane and is returned unchanged, on the
output scale set by `normalize_to_0_1`. With `backend="torch"`, a tile of two
colours is also returned unchanged. So is a tile without stain, where fewer
than 1 % of the pixels have an optical density of 0.15 or more in any channel
(a value of 205 or less on the [0, 255] scale). `fit` raises `ValueError` for
such a reference, and for one with fewer than 3 pixels that reach 0.15 in all
channels.

`precision="fast"` requires `backend="torch_cuda"`. Layout is **NCHW** (`C=3`) only.
Float inputs are always treated as `[0, 1]` (no `max()>1` heuristic).
For `uint8` input, values are rounded to the nearest level (torchstain truncates
instead), also before the division by 255 when `normalize_to_0_1` is set.

Negative values are clamped to 0. Pixels with NaN or +inf are left out of the fit
and of the statistics of each image, and stay NaN in the output. `ValueError` is
raised when such pixels leave fewer than 3 finite ones.

::: stainx.Macenko
    options:
      docstring_style: numpy
      show_root_heading: false
      members:
        - __init__
        - fit
        - transform
        - fit_transform
