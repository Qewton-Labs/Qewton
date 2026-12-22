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


_ORDER_IN_PROCESS = """
import pickle, sys
graph = pickle.load(sys.stdin.buffer)
print([(group.node.name, tuple(group.parameters.shape)) for group in graph.collect_trainable_parameters()])
"""


def test_the_order_is_the_same_in_every_process_holding_a_copy():
    """Copies of a graph in other processes (one per device) collect the
    parameters in the same order, whatever the hashes there are."""
    import os
    import pickle
    import subprocess
    import sys

    from qewton.algorithms.dl_models.fno import FNO
    from qewton.backends import use_backend
    from qewton.graphs.graphs import Graph

    with use_backend(TorchBackend):
        model = FNO(n_modes=(4, 4), in_channels=1, out_channels=1, hidden_channels=4, n_layers=2)
        graph = Graph()
        graph.add_node(model)
        graph.setup()
    data = pickle.dumps(graph)
    orders = {
        subprocess.run([sys.executable, "-c", _ORDER_IN_PROCESS], input=data, capture_output=True, check=True,
                       env={**os.environ, "PYTHONHASHSEED": str(seed)}).stdout.decode().strip().splitlines()[-1]
        for seed in (0, 1, 2)
    }
    assert len(orders) == 1
