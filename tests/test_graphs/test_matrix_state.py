"""Test matrix of the state of runs (graphs REQUIREMENTS RU5): case × backend.

A batch normalization keeps running statistics in StateNodes; a run in
training gives new ones, assigned after the run. Every case checks the
statistics (and outputs) against NumPy formulas of torch's batch norm:

- `run`, `run-compiled`: one training run of a graph, eager and compiled;
- `validation`: a run outside training leaves the state as it is;
- `shared`: two normalizations of one run read the same StateNodes, the
  second sees the statistics after the first;
- `replay`: evaluating the steps again (as derivatives do) reads the
  state the first evaluation read and changes nothing;
- `direct`: a BatchNorm node called outside a graph;
- `training`: Adam steps, where the backend evaluates the losses as a
  function (JAX), give the statistics of one evaluation per step;
- `training-lbfgs`: L-BFGS evaluates several times per step, each one
  starting from the statistics of the previous one.
"""

from __future__ import annotations

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS

from qewton.algorithms.building_blocks.conv import BatchNorm1D, FunctionalBatchNorm
from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.algorithms.building_blocks.state import StateNode
from qewton.backends import resolve_backend, use_backend
from qewton.config import dtypes as qd
from qewton.config.data_configurations import DataConfiguration
from qewton.graphs.graphs import Graph
from qewton.graphs.nodes import Node, OutputPort
from qewton.optim import LBFGS, Adam, OptimizationPhase
from qewton.optim.base import EvaluationPhase
from qewton.optim.trainer.function_trainer import FunctionBasedTrainer

MOMENTUM = 0.1
X = np.random.default_rng(0).normal(1.0, 2.0, (4, 3, 5))


class Values(Node):
    def __init__(self, value):
        super().__init__(name="values", backend=resolve_backend(value))
        self.value = value
        self._output_ports = [OutputPort(DataConfiguration.of_value(value), node=self, name="out")]

    def forward(self):
        return self.value


def _statistics(x, mean, var):
    """torch's update of the running statistics by a batch `x`."""
    axes = (0, 2)
    n = x.size // x.shape[1]
    return (
        (1 - MOMENTUM) * mean + MOMENTUM * x.mean(axes),
        (1 - MOMENTUM) * var + MOMENTUM * x.var(axes) * n / (n - 1),
    )


def _normalized(x):
    axes = (0, 2)
    return (x - x.mean(axes)[None, :, None]) / np.sqrt(x.var(axes)[None, :, None] + 1e-5)


def _numpy(backend, value):
    return np.asarray(backend.to_numpy(value), dtype=np.float64)


def _assert_state(backend, nodes, expected):
    for node, value in zip(nodes, expected):
        np.testing.assert_allclose(_numpy(backend, node.value), value, rtol=1e-5, atol=1e-6)


def _graph(backend):
    """x -> BatchNorm1D, with the node."""
    with use_backend(backend):
        x = Values(backend.build_tensor(X, qd.Float32))
        node = BatchNorm1D(num_features=3)
    graph = Graph()
    graph.connect(x.output_ports[0], node.input)
    graph.setup()
    return graph, node


def run(backend, compiled=False):
    graph, node = _graph(backend)
    graph.run(EvaluationPhase.TRAIN, compiled=compiled, keep=[node.output] if compiled else None)
    _assert_state(backend, [node.running_mean, node.running_var], _statistics(X, 0.0, 1.0))
    np.testing.assert_allclose(_numpy(backend, graph.value_of(node.output)), _normalized(X), rtol=1e-4, atol=1e-5)


def run_compiled(backend):
    run(backend, compiled=True)


def validation(backend):
    graph, node = _graph(backend)
    graph.run(EvaluationPhase.VALIDATION)
    _assert_state(backend, [node.running_mean, node.running_var], [np.zeros(3), np.ones(3)])


def _shared_graph(backend):
    """x -> norm 1 -> norm 2, both with the same StateNodes."""
    with use_backend(backend):
        x = Values(backend.build_tensor(X, qd.Float32))
        mean = StateNode(backend.math.zeros((3,)), name="mean")
        var = StateNode(backend.math.ones((3,)), name="var")
        first, second = FunctionalBatchNorm(dim=1), FunctionalBatchNorm(dim=1)
    graph = Graph()
    graph.connect(x.output_ports[0], first.input_ports[0])
    graph.connect(first.output_ports[0], second.input_ports[0])
    for norm in (first, second):
        graph.connect(mean.output_ports[0], norm.input_ports[1])
        graph.connect(var.output_ports[0], norm.input_ports[2])
    graph.setup()
    return graph, x, (mean, var), (first, second)


def shared(backend):
    graph, _, states, _ = _shared_graph(backend)
    graph.run(EvaluationPhase.TRAIN)
    after_first = _statistics(X, 0.0, 1.0)
    _assert_state(backend, states, _statistics(_normalized(X), *after_first))


def replay(backend):
    graph, x, states, (first, second) = _shared_graph(backend)
    graph.run(EvaluationPhase.TRAIN)
    values = dict(graph._values)
    output = _numpy(backend, values[((), second.output_ports[0])])
    statistics = [_numpy(backend, s.value) for s in states]
    # the steps a derivative of the output by the input evaluates again
    path = graph.plan.between(((), x.output_ports[0]), ((), second.output_ports[0]))
    replayed = path.replay(dict(values), EvaluationPhase.TRAIN)
    np.testing.assert_allclose(_numpy(backend, replayed[((), second.output_ports[0])]), output, rtol=1e-6)
    # the second normalization read the statistics after the first, again
    np.testing.assert_allclose(
        _numpy(backend, replayed[((), second.output_ports[1])]),
        _numpy(backend, values[((), second.output_ports[1])]),
        rtol=1e-6,
    )
    _assert_state(backend, states, statistics)


def direct(backend):
    with use_backend(backend):
        node = BatchNorm1D(num_features=3)
    node.setup()
    node.set_mode(EvaluationPhase.TRAIN)
    node(backend.build_tensor(X, qd.Float32))
    _assert_state(backend, [node.running_mean, node.running_var], _statistics(X, 0.0, 1.0))


def _train(backend, optimizer, learning_rate, steps, tmp_path):
    """Trains a scale w of the input of a batch norm on the loss
    mean((norm(w x) + w - 2)²), whose normalized part does not depend on w;
    returns the scale and the norm."""
    with use_backend(backend):
        scale = ParameterNode((1,), initial_value=backend.build_tensor([1.5], qd.Float32))
        norm = BatchNorm1D(num_features=3)
    scale.setup()
    norm.setup()
    norm.set_mode(EvaluationPhase.TRAIN)
    x = backend.build_tensor(X, qd.Float32)

    def loss(step, state):
        w = scale()
        return backend.math.mean((norm(x * w) + w - 2.0) ** 2)

    phase = OptimizationPhase(optimizer(backend=backend), learning_rate, steps)
    trainer = FunctionBasedTrainer(phase, [loss], [scale, norm], enable_logging=False, save_path=str(tmp_path))
    trainer.run(show_progress=False)
    return scale, norm


def training(backend, tmp_path):
    # learning rate 0: every one of the three evaluations sees the weight 1.5
    _, norm = _train(backend, Adam, 0.0, 3, tmp_path)
    mean, var = 0.0, 1.0
    for _ in range(3):
        mean, var = _statistics(X * 1.5, mean, var)
    _assert_state(backend, [norm.running_mean, norm.running_var], [mean, var])


def training_lbfgs(backend, tmp_path):
    _, norm = _train(backend, LBFGS, 0.1, 1, tmp_path)
    _, reference_norm = _train(_torch(), LBFGS, 0.1, 1, tmp_path / "torch")
    np.testing.assert_allclose(_numpy(backend, norm.running_mean.value),
                               _numpy(_torch(), reference_norm.running_mean.value), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_numpy(backend, norm.running_var.value),
                               _numpy(_torch(), reference_norm.running_var.value), rtol=1e-5, atol=1e-6)


def _torch():
    from qewton.backends.torch.base import TorchBackend

    return TorchBackend


CASES = {
    "run": run,
    "run-compiled": run_compiled,
    "validation": validation,
    "shared": shared,
    "replay": replay,
    "direct": direct,
    "training": training,
    "training-lbfgs": training_lbfgs,
}


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("case", CASES)
def test_state(backend, case, tmp_path):
    check = CASES[case]
    if "tmp_path" in check.__code__.co_varnames[: check.__code__.co_argcount]:
        check(backend, tmp_path)
    else:
        check(backend)
