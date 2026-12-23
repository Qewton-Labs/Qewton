"""Test matrix of exchanging tensors between backends with DLPack
(`exchanged`, `from_exchanged`) and of moving through it
(`Node.to_backend`): source backend × target backend × dtype × device ×
layout.

An exchanged tensor arrives with its values, dtype and device, sharing the
memory of the original. A move shares it too where the target computes on
the device of the value; a parameter is a copy, since optimizers write it
in place. Values are compared as NumPy arrays; dtypes without a NumPy type
(BFloat16, Complex32) after a cast to Float32 or Complex64.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
from backend_registry import BACKENDS

from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.algorithms.building_blocks.state import StateNode
from qewton.backends.base import DeepLearningBackend
from qewton.config import dtypes as qd
from qewton.config.devices import cpu, cuda

DTYPES = [
    qd.Bool, qd.UInt8, qd.Int32, qd.Int64, qd.BFloat16, qd.Float16, qd.Float32, qd.Float64,
    qd.Complex32, qd.Complex64, qd.Complex128,
]

DEVICES = [cpu] + ([cuda(0)] if torch.cuda.is_available() else [])

#: How the source tensor lies in memory.
LAYOUTS = ["dense", "transposed", "empty", "scalar"]

PAIRS = [pytest.param(a, b, id=f"{a.__name__}-{b.__name__}") for a, b in itertools.permutations(BACKENDS, 2)]

#: Where values are compared for dtypes without a NumPy type.
COMPARED_AS = {qd.BFloat16: qd.Float32, qd.Complex32: qd.Complex64}

#: (source, target, dtype name) -> reason; strict xfail until fixed.
KNOWN_DEFECTS: dict[tuple[str, str, str], str] = {}

#: (source, layout) -> why the case does not apply.
EXCLUDED = {
    ("TensorflowBackend", "transposed"): "TensorFlow has no views, and its transpose runs on the "
                                         "default GPU, not where the tensor is",
}


def values(dtype, layout) -> np.ndarray:
    """Small values every dtype can hold exactly, in the shape of `layout`."""
    data = {"dense": np.arange(6).reshape(2, 3), "transposed": np.arange(6).reshape(3, 2),
            "empty": np.zeros((0, 3)), "scalar": np.array(5)}[layout]
    if dtype is qd.Bool:
        return data % 2 == 1
    if dtype in (qd.Complex32, qd.Complex64, qd.Complex128):
        return data + 1j * data
    return data


def tensor(backend, dtype, device, layout):
    built = backend.build_tensor(values(dtype, layout), dtype, device)
    # a view of other strides in a library that has views
    return backend.math.transpose(built) if layout == "transposed" else built


def as_numpy(backend, data, dtype) -> np.ndarray:
    if dtype in COMPARED_AS:
        data = backend.cast_dtype(data, COMPARED_AS[dtype])
    return np.asarray(backend.to_numpy(data))


def skip_unless_both(source, target, dtype, device, layout="dense"):
    reason = EXCLUDED.get((source.__name__, layout))
    if reason is not None:
        pytest.skip(reason)
    for backend in (source, target):
        if not backend.dtypes.supports(dtype):
            pytest.skip(f"{backend.__name__} has no {dtype.__name__}")
        if device not in backend.available_devices():
            pytest.skip(f"{backend.__name__} cannot compute on {device}")
    reason = KNOWN_DEFECTS.get((source.__name__, target.__name__, dtype.__name__))
    if reason is not None:
        pytest.xfail(reason)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: d.__name__)
@pytest.mark.parametrize(("source", "target"), PAIRS)
def test_exchange(source, target, dtype, device, layout):
    skip_unless_both(source, target, dtype, device, layout)
    original = tensor(source, dtype, device, layout)
    exchanged = target.from_exchanged(source.exchanged(original))
    np.testing.assert_array_equal(as_numpy(target, exchanged, dtype), as_numpy(source, original, dtype))
    assert target.dtype_of(exchanged) is dtype
    assert target.device_of(exchanged) is arrives_on(source, dtype, device)


def arrives_on(source, dtype, device):
    """TensorFlow keeps int32 tensors in host memory, also on a GPU."""
    if source.__name__ == "TensorflowBackend" and dtype is qd.Int32:
        return cpu
    return device


#: How a move treats the memory of the old tensor, per node.
SHARES_MEMORY = {"state": True, "parameter": False}


def _node(kind, backend, device):
    value = backend.build_tensor(np.arange(4.0), qd.Float32, device)
    if kind == "state":
        return StateNode(value, backend=backend)
    return ParameterNode(shape=(4,), initial_value=value, backend=backend)


def _held(node):
    return node._value if isinstance(node, StateNode) else node.trainable_parameters.parameters


@pytest.mark.parametrize("kind", SHARES_MEMORY)
@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("source", [b for b in BACKENDS if issubclass(b, DeepLearningBackend)
                                    and b.__name__ != "TorchBackend"], ids=lambda b: b.__name__)
def test_a_move_shares_the_memory_of_data_but_not_of_parameters(source, device, kind):
    """torch, which writes in place, shows whether the old tensor changes
    with the moved one."""
    from qewton.backends.torch.base import TorchBackend

    node = _node(kind, source, device)
    node.setup() if kind == "parameter" else None
    old = _held(node)
    node.to_backend(TorchBackend)
    with torch.no_grad():
        _held(node).add_(10)
    changed = as_numpy(source, old, qd.Float32)[0] == 10
    assert changed == SHARES_MEMORY[kind]
    assert TorchBackend.device_of(_held(node)) is device


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("dtype", [qd.Int32, qd.BFloat16, qd.Float32], ids=lambda d: d.__name__)
@pytest.mark.parametrize(("source", "target"), PAIRS)
def test_a_moved_tensor_keeps_values_dtype_and_device(source, target, dtype, device):
    skip_unless_both(source, target, dtype, device)
    node = StateNode(source.build_tensor(values(dtype, "dense"), dtype, device), backend=source)
    expected = as_numpy(source, node._value, dtype)
    node.to_backend(target)
    np.testing.assert_array_equal(as_numpy(target, node._value, dtype), expected)
    assert target.dtype_of(node._value) is dtype
    assert target.device_of(node._value) is device
