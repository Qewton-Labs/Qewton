from enum import Enum


class Float32Precision(Enum):
    """How float32 matrix products and convolutions are computed on GPUs.

    Set for every backend with :func:`~qewton.backends.set_float32_precision`.
    """

    FULL = "full"
    """Full float32 precision; accurate, e.g. for derivatives of networks."""

    TF32 = "tf32"
    """TensorFloat-32 on GPUs that have it (NVIDIA Ampere and later): inputs
    rounded to a 10-bit mantissa, sums in float32. Faster for large networks,
    about three decimal digits of the inputs are kept."""
