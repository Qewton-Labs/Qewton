"""Test matrix of transfers: source device × target device × backend.

A transfer brings values to the target device unchanged. A device the
backend cannot use raises ValueError.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from backend_registry import BACKEND_PARAMS

from qewton.config import dtypes as qd
from qewton.config.devices import cpu, cuda

DEVICES = [cpu] + ([cuda(0)] if torch.cuda.is_available() else [])

#: Two values of different dtype and shape, e.g. inputs and targets.
ITEMS = [
    (np.arange(24).reshape(6, 2, 2), qd.Float32),
    (np.arange(6).reshape(6, 1) * 10, qd.Int64),
]


def unsupported(backend, device) -> bool:
    return backend.__name__ == "NumPyBackend" and device != cpu


@pytest.mark.parametrize("target", DEVICES, ids=str)
@pytest.mark.parametrize("source", DEVICES, ids=str)
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_transfer(backend, source, target):
    if unsupported(backend, source):
        pytest.skip("the backend cannot hold data on this device")
    data = [backend.build_tensor(values, dtype, source) for values, dtype in ITEMS]
    if unsupported(backend, target):
        with pytest.raises(ValueError):
            backend.transfer.start(data, target)
        return
    moved = backend.transfer.start(data, target).result()
    for value, (values, dtype) in zip(moved, ITEMS):
        assert backend.device_of(value) == target
        assert backend.dtype_of(value) is dtype
        np.testing.assert_array_equal(backend.to_numpy(value), values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_torch_transfers_a_broadcast_view_to_a_gpu():
    """A data set may return a value broadcast without copying (e.g. the same
    values for every sample of a batch); its elements share memory."""
    from qewton.backends.torch.base import TorchBackend

    shared = torch.arange(3.0)[None].expand(4, 3)
    moved = TorchBackend.transfer.start([shared], cuda(0)).result()[0]
    assert TorchBackend.device_of(moved) == cuda(0)
    np.testing.assert_array_equal(moved.cpu().numpy(), shared.numpy())
