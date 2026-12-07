"""JAX's types for Qewton's dtypes."""

import jax.numpy as jnp

from qewton.backends.dtype_table import DTypeTable
from qewton.config import dtypes as qd

DTYPES = DTypeTable(
    "JaxBackend",
    {
        qd.BFloat16: jnp.bfloat16,
        qd.Float16: jnp.float16,
        qd.Float32: jnp.float32,
        qd.Float64: jnp.float64,
        qd.Complex64: jnp.complex64,
        qd.Complex128: jnp.complex128,
        qd.UInt8: jnp.uint8,
        qd.UInt16: jnp.uint16,
        qd.UInt32: jnp.uint32,
        qd.UInt64: jnp.uint64,
        qd.Int8: jnp.int8,
        qd.Int16: jnp.int16,
        qd.Int32: jnp.int32,
        qd.Int64: jnp.int64,
        qd.Bool: jnp.bool_,
    },
)
