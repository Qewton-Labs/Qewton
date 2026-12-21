"""The TensorFlow backend.

TensorFlow reserves most of a GPU's memory at its first use unless told
not to; Qewton shares the GPU with other backends and processes, so memory
grows as needed (`TF_FORCE_GPU_ALLOW_GROWTH`), unless the user set it.
Tensors behave like NumPy arrays (indexing with arrays and masks, `.T`,
NumPy's type promotion), as the values of every other backend do.
"""

import os

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import tensorflow.experimental.numpy as _tnp  # noqa: E402

_tnp.experimental_enable_numpy_behavior(prefer_float32=True)
