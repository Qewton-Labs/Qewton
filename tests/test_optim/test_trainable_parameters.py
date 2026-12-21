"""Trainable parameters: their values and binding other values for a run."""

from __future__ import annotations

import torch

from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.backends.torch.base import TorchBackend
from qewton.config import dtypes as qd


def _parameter(values) -> ParameterNode:
    node = ParameterNode((2,), initial_value=TorchBackend.build_tensor(values, dtype=qd.Float64),
                         backend=TorchBackend)
    node.setup()
    return node


def test_the_values_are_those_of_the_nodes_in_order():
    first, second = _parameter([1.0, 2.0]), _parameter([3.0, 4.0])
    parameters = first.trainable_parameters + second.trainable_parameters
    assert [v.tolist() for v in parameters.values()] == [[1.0, 2.0], [3.0, 4.0]]


def test_bound_values_are_used_inside_and_the_own_ones_restored_after():
    first, second = _parameter([1.0, 2.0]), _parameter([3.0, 4.0])
    parameters = first.trainable_parameters + second.trainable_parameters
    other = [torch.zeros(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64)]
    with parameters.bound(other):
        assert first().tolist() == [0.0, 0.0] and second().tolist() == [1.0, 1.0]
    assert first().tolist() == [1.0, 2.0] and second().tolist() == [3.0, 4.0]


def test_own_values_are_restored_when_the_run_fails():
    node = _parameter([1.0, 2.0])
    try:
        with node.trainable_parameters.bound([torch.zeros(2, dtype=torch.float64)]):
            raise RuntimeError("run failed")
    except RuntimeError:
        pass
    assert node().tolist() == [1.0, 2.0]
