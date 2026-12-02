"""PyTorch's types for Qewton's dtypes."""

import torch

from qewton.backends.dtype_table import DTypeTable
from qewton.config import dtypes as qd

DTYPES = DTypeTable(
    "TorchBackend",
    {
        qd.BFloat16: torch.bfloat16,
        qd.Float16: torch.float16,
        qd.Float32: torch.float32,
        qd.Float64: torch.float64,
        qd.Complex32: torch.complex32,
        qd.Complex64: torch.complex64,
        qd.Complex128: torch.complex128,
        qd.UInt8: torch.uint8,
        qd.UInt16: torch.uint16,
        qd.UInt32: torch.uint32,
        qd.UInt64: torch.uint64,
        qd.Int8: torch.int8,
        qd.Int16: torch.int16,
        qd.Int32: torch.int32,
        qd.Int64: torch.int64,
        qd.Bool: torch.bool,
    },
)
