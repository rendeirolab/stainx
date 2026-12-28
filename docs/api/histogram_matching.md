# HistogramMatching

Per-channel histogram matching. Supports NCHW (`channel_axis=1` or `-3`) and
NHWC (`channel_axis=-1` or `3`). Float inputs are always treated as `[0, 1]`.
`transform` needs as many channels as the reference given to `fit`.

`transform` matches the histogram of each image on its own, so the output of an
image does not depend on the other images in the batch. A batch of reference
images passed to `fit` is pooled.

::: stainx.HistogramMatching
    options:
      docstring_style: numpy
      show_root_heading: false
      members:
        - __init__
        - fit
        - transform
        - fit_transform
