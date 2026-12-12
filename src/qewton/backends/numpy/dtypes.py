"""NumPy's types for Qewton's dtypes."""

import numpy as np

from qewton.backends.dtype_table import DTypeTable
from qewton.config import dtypes as qd

#: NumPy has no bfloat16 and no complex32.
DTYPES = DTypeTable(
    "NumPyBackend",
    {
        qd.Float16: np.float16,
        qd.Float32: np.float32,
        qd.Float64: np.float64,
        qd.Complex64: np.complex64,
        qd.Complex128: np.complex128,
        qd.UInt8: np.uint8,
        qd.UInt16: np.uint16,
        qd.UInt32: np.uint32,
        qd.UInt64: np.uint64,
        qd.Int8: np.int8,
        qd.Int16: np.int16,
        qd.Int32: np.int32,
        qd.Int64: np.int64,
        qd.Bool: np.bool_,
    },
)
