# Reinhard

LAB mean/std stain normalization. Layout is **NCHW** (`C=3`) only.
Float inputs are always treated as `[0, 1]`.
`uint8` output is rounded to the nearest level (torchstain truncates instead).
A tile of a single colour has nothing to normalize and is returned unchanged.

::: stainx.Reinhard
    options:
      docstring_style: numpy
      show_root_heading: false
      members:
        - __init__
        - fit
        - transform
        - fit_transform
