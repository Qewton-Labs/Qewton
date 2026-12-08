"""Test matrix of the tensor methods of backends: method × dtype × device × backend.

A dtype a backend has no type for (None or False in its dtype table) must
raise ValueError, as must a device it cannot use; `available_devices`
lists the devices it can use. Values are compared as
NumPy arrays; dtypes without a NumPy type (BFloat16, Complex32) are
compared after a cast to Float32 or Complex64.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from backend_registry import BACKEND_PARAMS, DL_BACKEND_PARAMS

from qewton.config import dtypes as qd
from qewton.config.devices import cpu, cuda

DTYPES = [
    qd.Bool, qd.UInt8, qd.UInt16, qd.UInt32, qd.UInt64, qd.Int8, qd.Int16, qd.Int32, qd.Int64,
    qd.BFloat16, qd.Float16, qd.Float32, qd.Float64, qd.Complex32, qd.Complex64, qd.Complex128,
]

DEVICES = [cpu] + ([cuda(0)] if torch.cuda.is_available() else [])

#: The NumPy type of each dtype; BFloat16 and Complex32 have none.
NUMPY_TYPES = {
    qd.Bool: np.bool_, qd.UInt8: np.uint8, qd.UInt16: np.uint16, qd.UInt32: np.uint32,
    qd.UInt64: np.uint64, qd.Int8: np.int8, qd.Int16: np.int16, qd.Int32: np.int32,
    qd.Int64: np.int64, qd.Float16: np.float16, qd.Float32: np.float32, qd.Float64: np.float64,
    qd.Complex64: np.complex64, qd.Complex128: np.complex128,
}

#: Where values are compared for dtypes without a NumPy type.
COMPARED_AS = {qd.BFloat16: qd.Float32, qd.Complex32: qd.Complex64}


def data(dtype) -> np.ndarray:
    """Small values every dtype can hold exactly."""
    values = np.array([[0, 1, 2], [3, 4, 5]])
    if dtype is qd.Bool:
        return values % 2 == 1
    if dtype in (qd.Complex32, qd.Complex64, qd.Complex128):
        return values + 1j * values[::-1]
    return values


def supports(backend, dtype) -> bool:
    return backend.dtypes.supports(dtype)


def as_numpy(backend, tensor, dtype) -> np.ndarray:
    if dtype in COMPARED_AS:
        tensor = backend.cast_dtype(tensor, COMPARED_AS[dtype])
    return np.asarray(backend.to_numpy(tensor))


def unsupported_device(backend, device) -> bool:
    return backend.__name__ == "NumPyBackend" and device != cpu


#: (backend name, method, dtype name or device) -> reason; strict xfail until fixed.
KNOWN_DEFECTS = {}


def xfail_known(request, backend, method, key):
    reason = KNOWN_DEFECTS.get((backend.__name__, method, key))
    if reason is not None:
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: d.__name__)
def test_build_tensor(backend, dtype, device, request):
    if unsupported_device(backend, device):
        pytest.skip("device not supported by this backend: test_unsupported_device")
    if not supports(backend, dtype):
        xfail_known(request, backend, "build_tensor", dtype.__name__)
        with pytest.raises(ValueError):
            backend.build_tensor(data(dtype), dtype=dtype, device=device)
        return
    tensor = backend.build_tensor(data(dtype), dtype=dtype, device=device)
    assert backend.dtype_of(tensor) is dtype
    assert backend.device_of(tensor) == device
    np.testing.assert_array_equal(as_numpy(backend, tensor, dtype), data(dtype))


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("device", DEVICES, ids=str)
def test_unsupported_device(backend, device, request):
    if not unsupported_device(backend, device):
        pytest.skip("device supported by this backend")
    xfail_known(request, backend, "build_tensor", str(device))
    with pytest.raises(ValueError):
        backend.build_tensor(data(qd.Int64), dtype=qd.Int64, device=device)


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("device", DEVICES, ids=str)
def test_available_devices(backend, device):
    """`available_devices` lists the CPU first and exactly the devices of
    `DEVICES` the backend builds tensors on."""
    available = backend.available_devices()
    assert available[0] == cpu
    assert (device in available) == (not unsupported_device(backend, device))
    for usable in available:
        assert backend.device_of(backend.build_tensor(data(qd.Float32), dtype=qd.Float32, device=usable)) == usable


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: d.__name__)
def test_cast_dtype(backend, dtype, request):
    source = backend.build_tensor(data(qd.Int64), dtype=qd.Int64)
    if not supports(backend, dtype):
        xfail_known(request, backend, "cast_dtype", dtype.__name__)
        with pytest.raises(ValueError):
            backend.cast_dtype(source, dtype)
        return
    if dtype in (qd.Complex32, qd.Complex64, qd.Complex128, qd.Bool):
        source = backend.build_tensor(data(dtype), dtype=qd.Complex128 if dtype is not qd.Bool else qd.Bool)
    cast = backend.cast_dtype(source, dtype)
    assert backend.dtype_of(cast) is dtype
    np.testing.assert_array_equal(as_numpy(backend, cast, dtype), data(dtype))


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("dtype", [d for d in DTYPES if d in NUMPY_TYPES], ids=lambda d: d.__name__)
def test_to_numpy(backend, dtype):
    if not supports(backend, dtype):
        pytest.skip("dtype not supported by this backend")
    array = backend.to_numpy(backend.build_tensor(data(dtype), dtype=dtype))
    assert isinstance(array, np.ndarray)
    assert array.dtype == np.dtype(NUMPY_TYPES[dtype])
    np.testing.assert_array_equal(array, data(dtype))


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("dtype", [d for d in DTYPES if d in NUMPY_TYPES], ids=lambda d: d.__name__)
def test_from_numpy(backend, dtype):
    if not supports(backend, dtype):
        pytest.skip("dtype not supported by this backend")
    tensor = backend.from_numpy(data(dtype).astype(NUMPY_TYPES[dtype]), dtype=dtype)
    assert backend.dtype_of(tensor) is dtype
    np.testing.assert_array_equal(np.asarray(backend.to_numpy(tensor)), data(dtype))


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("target", DEVICES, ids=str)
@pytest.mark.parametrize("source", DEVICES, ids=str)
def test_to(backend, source, target, request):
    if unsupported_device(backend, source):
        pytest.skip("the backend cannot build tensors on the source device")
    tensor = backend.build_tensor(data(qd.Float32), dtype=qd.Float32, device=source)
    if unsupported_device(backend, target):
        xfail_known(request, backend, "to", str(target))
        with pytest.raises(ValueError):
            backend.to(tensor, target)
        return
    moved = backend.to(tensor, target)
    assert backend.device_of(moved) == target
    assert backend.dtype_of(moved) is qd.Float32
    np.testing.assert_array_equal(np.asarray(backend.to_numpy(moved)), data(qd.Float32))


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: d.__name__)
def test_save_and_load(backend, dtype, tmp_path, request):
    if not supports(backend, dtype):
        pytest.skip("dtype not supported by this backend")
    xfail_known(request, backend, "save_load", dtype.__name__)
    tensor = backend.build_tensor(data(dtype), dtype=dtype)
    backend.save_data(tensor, tmp_path / "data")
    loaded = backend.load_data(tmp_path / "data")
    assert backend.dtype_of(loaded) is dtype
    np.testing.assert_array_equal(as_numpy(backend, loaded, dtype), data(dtype))


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("dtype", [d for d in DTYPES if d in NUMPY_TYPES], ids=lambda d: d.__name__)
def test_memory_consumption(backend, dtype):
    if not supports(backend, dtype):
        pytest.skip("dtype not supported by this backend")
    tensor = backend.build_tensor(data(dtype), dtype=dtype)
    assert backend.memory_consumption(tensor) == data(dtype).astype(NUMPY_TYPES[dtype]).nbytes


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_build_tensor_copies_its_input(backend, request):
    """The tensor does not share memory with the data it was built from:
    changing one leaves the other unchanged (e.g. an optimizer updating a
    parameter in place), as in backends whose tensors are immutable."""
    xfail_known(request, backend, "build_tensor", "copy")
    source = np.zeros(3)
    tensor = backend.build_tensor(source, dtype=qd.Float64)
    source[...] = 1.0
    np.testing.assert_array_equal(np.asarray(backend.to_numpy(tensor)), np.zeros(3))
