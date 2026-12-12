"""Shared registries and checks of the backend matrices.

A matrix cell builds its inputs as NumPy arrays from an explicit `Input`,
computes the expected result with a reference on these arrays, converts
the inputs to the backend under test and compares its result with
`assert_matches`.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from qewton.config import dtypes as qd



# region: inputs


class Kind(enum.Enum):
    """What an input holds. FLOAT and COMPLEX follow the float dtype of the
    cell (Float32 or Float64, Complex64 or Complex128)."""

    FLOAT = "float"
    COMPLEX = "complex"
    INT = "int"
    BOOL = "bool"


@dataclass(frozen=True)
class Input:
    """An input array: its shape, kind and the range of its values
    (`low` inclusive, `high` exclusive for integers). `first` are values
    put at the first positions (in flat order), e.g. NaN or zeros."""

    shape: tuple[int, ...]
    kind: Kind = Kind.FLOAT
    low: float = -2.0
    high: float = 2.0
    first: tuple = ()

    def build(self, rng: np.random.Generator, float_dtype: Any) -> np.ndarray:
        if self.kind is Kind.BOOL:
            return rng.random(self.shape) < 0.5
        if self.kind is Kind.INT:
            return rng.integers(int(self.low), int(self.high), self.shape, dtype=np.int64)
        values = rng.uniform(self.low, self.high, self.shape)
        if self.kind is Kind.COMPLEX:
            values = values + 1j * rng.uniform(self.low, self.high, self.shape)
        array = values.astype(numpy_dtype(float_dtype, self.kind))
        array.reshape(-1)[: len(self.first)] = self.first
        return array


def F(*shape: int, **values) -> Input:
    """A float input of this shape."""
    return Input(shape, Kind.FLOAT, **values)


def C(*shape: int, **values) -> Input:
    """A complex input of this shape."""
    return Input(shape, Kind.COMPLEX, **values)


def I(*shape: int, low: int = -5, high: int = 6) -> Input:  # noqa: E743
    """An integer input of this shape."""
    return Input(shape, Kind.INT, low, high)


def B(*shape: int) -> Input:
    """A boolean input of this shape."""
    return Input(shape, Kind.BOOL)


#: Value ranges of inputs.
POSITIVE = {"low": 0.1, "high": 2.0}
UNIT = {"low": -0.9, "high": 0.9}
ABOVE_ONE = {"low": 1.1, "high": 3.0}
#: NaN and infinities first.
SPECIAL = {"first": (np.nan, np.inf, -np.inf)}
#: Zeros first.
ZEROS = {"first": (0.0, 0.0)}

FLOAT_DTYPES = [qd.Float32, qd.Float64]


def numpy_dtype(float_dtype: Any, kind: Kind) -> Any:
    if kind is Kind.COMPLEX:
        return np.complex64 if float_dtype is qd.Float32 else np.complex128
    return np.float32 if float_dtype is qd.Float32 else np.float64


def build_inputs(value: Any, rng: np.random.Generator, float_dtype: Any) -> Any:
    """NumPy arrays for every `Input` in `value` (also inside lists and
    tuples); other values stay as they are."""
    if isinstance(value, Input):
        return value.build(rng, float_dtype)
    if isinstance(value, dict):
        return {k: build_inputs(v, rng, float_dtype) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(build_inputs(v, rng, float_dtype) for v in value)
    return value


def uses_floats(value: Any) -> bool:
    if isinstance(value, Input):
        return value.kind in (Kind.FLOAT, Kind.COMPLEX)
    if isinstance(value, (list, tuple)):
        return any(uses_floats(v) for v in value)
    if isinstance(value, dict):
        return any(uses_floats(v) for v in value.values())
    return False


# endregion

# region: conversion


QEWTON_TO_NUMPY = {
    qd.Float16: np.float16,
    qd.Float32: np.float32,
    qd.Float64: np.float64,
    qd.Complex64: np.complex64,
    qd.Complex128: np.complex128,
    qd.Int8: np.int8,
    qd.Int16: np.int16,
    qd.Int32: np.int32,
    qd.Int64: np.int64,
    qd.UInt8: np.uint8,
    qd.Bool: np.bool_,
}


def numpy_arguments(value: Any) -> Any:
    """Qewton dtype markers replaced by NumPy dtypes, for references."""
    if isinstance(value, type) and value in QEWTON_TO_NUMPY:
        return QEWTON_TO_NUMPY[value]
    if isinstance(value, dict):
        return {k: numpy_arguments(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(numpy_arguments(v) for v in value)
    return value


def to_backend(backend, value: Any) -> Any:
    """NumPy arrays in `value` as tensors of `backend`, keeping their dtype."""
    if isinstance(value, np.ndarray):
        return backend.build_tensor(value, dtype=_qewton_dtype(value.dtype))
    if isinstance(value, dict):
        return {k: to_backend(backend, v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_backend(backend, v) for v in value)
    return value


def _qewton_dtype(dtype: np.dtype) -> Any:
    for marker, numpy_type in QEWTON_TO_NUMPY.items():
        if np.dtype(numpy_type) == dtype:
            return marker
    raise ValueError(f"No Qewton dtype for {dtype}.")


def to_numpy(backend, value: Any) -> Any:
    """Tensors of `backend` in `value` as NumPy arrays; Python numbers stay."""
    if isinstance(value, backend.default_dtype):
        return np.asarray(backend.to_numpy(value))
    if isinstance(value, (list, tuple)):  # also named tuples, as plain tuples
        return tuple(to_numpy(backend, v) for v in value)
    return value


# endregion

# region: checks


#: (rtol, atol) per dtype of the expected result.
TOLERANCES = {
    np.dtype(np.float16): (1e-3, 1e-3),
    np.dtype(np.float32): (1e-5, 1e-6),
    np.dtype(np.float64): (1e-12, 1e-12),
    np.dtype(np.complex64): (1e-5, 1e-6),
    np.dtype(np.complex128): (1e-12, 1e-12),
}


def assert_matches(result: Any, expected: Any, rtol_scale: float = 1.0, path: str = "result"):
    """`result` equals `expected` in structure, shape, dtype and values
    (floats within the tolerance of their dtype, NaN where expected is
    NaN)."""
    if isinstance(expected, (list, tuple)):
        assert isinstance(result, (list, tuple)), f"{path}: expected a sequence, got {type(result)}"
        assert len(result) == len(expected), f"{path}: length {len(result)} != {len(expected)}"
        for i, (r, e) in enumerate(zip(result, expected)):
            assert_matches(r, e, rtol_scale, f"{path}[{i}]")
        return
    if not isinstance(expected, np.ndarray):
        if isinstance(expected, (np.generic, float, complex)) and not isinstance(expected, bool):
            expected = np.asarray(expected)
        else:
            assert np.array_equal(np.asarray(result), np.asarray(expected)), f"{path}: {result!r} != {expected!r}"
            return
    result = np.asarray(result)
    assert result.shape == expected.shape, f"{path}: shape {result.shape} != {expected.shape}"
    assert result.dtype == expected.dtype, f"{path}: dtype {result.dtype} != {expected.dtype}"
    if expected.dtype in TOLERANCES:
        rtol, atol = TOLERANCES[expected.dtype]
        np.testing.assert_allclose(
            result, expected, rtol=rtol * rtol_scale, atol=atol * rtol_scale, equal_nan=True, err_msg=path
        )
    else:
        np.testing.assert_array_equal(result, expected, err_msg=path)


# endregion
