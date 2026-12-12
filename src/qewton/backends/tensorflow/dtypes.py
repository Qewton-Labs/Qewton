"""TensorFlow's types for Qewton's dtypes."""

import tensorflow as tf

from qewton.backends.dtype_table import DTypeTable
from qewton.config import dtypes as qd

DTYPES = DTypeTable(
    "TensorflowBackend",
    {
        qd.BFloat16: tf.bfloat16,
        qd.Float16: tf.float16,
        qd.Float32: tf.float32,
        qd.Float64: tf.float64,
        qd.Complex64: tf.complex64,
        qd.Complex128: tf.complex128,
        qd.UInt8: tf.uint8,
        qd.UInt16: tf.uint16,
        qd.UInt32: tf.uint32,
        qd.UInt64: tf.uint64,
        qd.Int8: tf.int8,
        qd.Int16: tf.int16,
        qd.Int32: tf.int32,
        qd.Int64: tf.int64,
        qd.Bool: tf.bool,
    },
)


def as_tensor(value, dtype) -> tf.Tensor:
    """`value` as a tensor of `dtype`: a tensor is cast, a Python or NumPy
    value converted directly (`tf.cast` would first make float32 of a
    Python float, with NumPy behavior)."""
    if isinstance(value, tf.Tensor):
        return tf.cast(value, dtype)
    return tf.constant(value, dtype)
