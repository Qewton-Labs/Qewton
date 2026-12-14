"""Test matrix of the steps of runs (graphs REQUIREMENTS RU4, `Graph.run(step=)`): case ×
backend.

A graph of a shuffling DataLoader and a `Noise` node (a `RANDOM` node);
runs of the same step in a phase are repetitions of one evaluation:

- `same-step`: a run of the same step gives the same batch and noise, a
  run of the next step the next batch and other noise, also compiled;
- `keys-of-steps`: the noise of a step depends on seed, phase and step,
  not on the runs before;
- `phases-apart`: validation runs between training runs change neither
  the training batches nor its noise;
- `counter`: a run without step follows the last step of its phase;
- `outside-runs`: after a run, the nodes have no step.

In training (DL backends), all evaluations of an L-BFGS step see one
batch (`GraphBasedTrainer`) and draw the same numbers
(`FunctionBasedTrainer`): `test_lbfgs_step_evaluates_one_batch_and_key`;
compiled, on a GPU if there is one (torch: a CUDA graph replayed per
evaluation), a random node draws the same numbers in every evaluation of
a step: `test_compiled_lbfgs_step_draws_once`.
"""

from __future__ import annotations

import numpy as np
import pytest
from backend_registry import BACKEND_PARAMS, DL_BACKEND_PARAMS

import qewton
from qewton.algorithms import FCN
from qewton.backends import TensorType, use_backend
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config import dtypes as qd
from qewton.constraints import MSEConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.graphs.graphs import Graph
from qewton.graphs.node_properties import DEFAULT_PROPERTIES, NodeProperty
from qewton.graphs.nodes import Node
from qewton.optim import LBFGS, GraphBasedTrainer, OptimizationPhase
from qewton.optim.base import EvaluationPhase
from qewton.optim.trainer.function_trainer import FunctionBasedTrainer

TRAIN, VALIDATION = EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION
DATA = np.arange(1, 25, dtype=np.float64).reshape(12, 2)


class Noise(Node):
    properties = DEFAULT_PROPERTIES | {NodeProperty.RANDOM}

    def forward(self, x: TensorType) -> TensorType:
        return x * self.backend.random.normal(tuple(int(n) for n in x.shape))


class BatchNoise(Node):
    """`Noise` for batches of 3 rows, on the device of its input (also
    while traced)."""

    properties = DEFAULT_PROPERTIES | {NodeProperty.RANDOM}

    def forward(self, x: TensorType) -> TensorType:
        return x * self.backend.random.normal((3, 1), device=self.backend.device_of(x))


class RecordingLoader(DataLoader):
    """A DataLoader that records the step and the first column of each
    batch it returns, on the host or inside a training step."""

    def forward(self):
        batch = super().forward()
        self._record(batch)
        return batch

    def step_inputs(self):
        # inside a training step: the batch is fixed by the step inputs,
        # prepared once per step on the host
        fixed, varying = super().step_inputs()
        self._record(self.forward_in_step(fixed, varying))
        return fixed, varying

    def _record(self, batch):
        self.seen.append((self.step, np.asarray(self.backend.to_numpy(batch[0]))[:, 0].tolist()))


def _loader(backend, data, batch_size, splitting_ratio=(0.5, 0.5, 0.0)):
    configs = [DataConfiguration(BatchAxes(len(data)), FeatureAxes(shape=(1,)))] * 2
    values = [backend.build_tensor(data[:, :1], qd.Float32), backend.build_tensor(data[:, 1:], qd.Float32)]
    loader = RecordingLoader(ArrayLikeDataSet(values, configs, backend), batch_size,
                             splitting_ratio=splitting_ratio, shuffle_seed=7)
    loader.seen = []
    return loader


def _graph(backend):
    """loader -> Noise; returns the graph, the loader and the noise node."""
    with use_backend(backend):
        loader = _loader(backend, DATA, batch_size=2)
        noise = Noise()
    graph = Graph()
    graph.connect(loader.output_ports[0], noise.input_ports[0])
    graph.setup()
    graph.seed(3)
    return graph, loader, noise


def _run(backend, graph, nodes, mode=TRAIN, step=None, compiled=False):
    """The batch and the noise of a run."""
    _, loader, noise = nodes
    graph.run(mode, step=step, compiled=compiled, keep=[noise.output_ports[0]])
    return loader.seen[-1][1], np.asarray(backend.to_numpy(graph.value_of(noise.output_ports[0])))


def same_step(backend):
    for compiled in (False, True):
        graph, *nodes = _graph(backend)
        nodes = (graph, *nodes)
        batch, noise = _run(backend, graph, nodes, step=3, compiled=compiled)
        again, noise_again = _run(backend, graph, nodes, step=3, compiled=compiled)
        assert again == batch
        np.testing.assert_array_equal(noise_again, noise)
        following, other = _run(backend, graph, nodes, step=4, compiled=compiled)
        assert following != batch
        assert not np.allclose(_factor(following, other), _factor(batch, noise))


def _factor(batch, noise):
    """The normal numbers the noise multiplied the batch with (no data
    value is 0)."""
    return noise / np.asarray(batch)[:, None]


def keys_of_steps(backend):
    graph, *nodes = _graph(backend)
    nodes = (graph, *nodes)
    for _ in range(4):
        _run(backend, graph, nodes)
    after_runs = _factor(*_run(backend, graph, nodes))
    fresh, *fresh_nodes = _graph(backend)
    directly = _factor(*_run(backend, fresh, (fresh, *fresh_nodes), step=4))
    np.testing.assert_allclose(directly, after_runs, rtol=1e-6)


def phases_apart(backend):
    alone, *alone_nodes = _graph(backend)
    mixed, *mixed_nodes = _graph(backend)
    for _ in range(4):
        batch, noise = _run(backend, alone, (alone, *alone_nodes))
        _run(backend, mixed, (mixed, *mixed_nodes), mode=VALIDATION)
        mixed_batch, mixed_noise = _run(backend, mixed, (mixed, *mixed_nodes))
        assert mixed_batch == batch
        np.testing.assert_array_equal(mixed_noise, noise)


def counter(backend):
    graph, *nodes = _graph(backend)
    nodes = (graph, *nodes)
    _run(backend, graph, nodes, step=5)
    following = _factor(*_run(backend, graph, nodes))
    other, *other_nodes = _graph(backend)
    np.testing.assert_allclose(_factor(*_run(backend, other, (other, *other_nodes), step=6)), following,
                               rtol=1e-6)
    assert nodes[1].seen[-1][0] == 6


def outside_runs(backend):
    graph, loader, noise = _graph(backend)
    _run(backend, graph, (graph, loader, noise), step=2)
    assert loader.step is None and noise.step is None


CASES = {
    "same-step": same_step,
    "keys-of-steps": keys_of_steps,
    "phases-apart": phases_apart,
    "counter": counter,
    "outside-runs": outside_runs,
}


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("case", CASES)
def test_steps(backend, case):
    CASES[case](backend)


def _assert_one_per_step(seen, once: bool = False):
    """Several evaluations per step (`once`: exactly one), the same value
    within a step, other values in other steps."""
    by_step: dict = {}
    for step, value in seen:
        by_step.setdefault(step, []).append(value)
    assert len(by_step) == 2
    assert all(len(values) == 1 if once else len(values) > 1 for values in by_step.values())
    for values in by_step.values():
        for value in values[1:]:
            np.testing.assert_array_equal(value, values[0])
    first, second = by_step.values()
    assert not np.array_equal(first[0], second[0])


def _model(backend):
    with use_backend(backend):
        return FCN(in_neurons=1, hidden_neurons=8, out_neurons=1, n_hidden_layers=1)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("trainer", ["graph", "function"])
def test_lbfgs_step_evaluates_one_batch_and_key(backend, trainer, tmp_path):
    backend.random.set_seed(0)
    phase = OptimizationPhase(optimizer=LBFGS(backend=backend), lr=0.5, max_iterations=2)
    model = _model(backend)
    if trainer == "graph":
        with use_backend(backend):
            loader = _loader(backend, DATA / 24.0, batch_size=3, splitting_ratio=(1.0, 0.0, 0.0))
            constraint = MSEConstraint()
        graph = qewton.Graph()
        graph.connect(loader.output_ports[0], model.input_ports[0])
        graph.connect(model.output_ports[0], constraint.input_1)
        graph.connect(loader.output_ports[1], constraint.input_2)
        GraphBasedTrainer([phase], [graph], [constraint], save_path=str(tmp_path),
                          enable_logging=False).run(show_progress=False)
        # the loader runs on the host once per step; its batch is an input
        # of every evaluation
        _assert_one_per_step([(step, batch) for step, batch in loader.seen], once=True)
        return
    x = backend.build_tensor(DATA[:, :1] / 24.0, qd.Float32)
    drawn = []

    def loss(step, state):
        noise = backend.random.normal((12, 1))
        drawn.append((state.iteration, np.asarray(backend.to_numpy(noise))))
        return backend.math.mean((model(x) - x - 0.1 * noise) ** 2)

    FunctionBasedTrainer(phase, [loss], [model], enable_logging=False,
                         save_path=str(tmp_path)).run(show_progress=False)
    _assert_one_per_step(drawn)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_compiled_lbfgs_step_draws_once(backend, tmp_path, monkeypatch):
    import torch

    from qewton.backends.lbfgs import LBFGS as SharedLBFGS

    # a step too small to change the parameters: evaluations of a step
    # differ only if they draw differently
    phase = OptimizationPhase(optimizer=LBFGS(backend=backend), lr=1e-12, max_iterations=2,
                              optimizer_args={"max_iter": 3, "tolerance_change": 0.0})
    model = _model(backend)
    with use_backend(backend):
        loader = _loader(backend, DATA / 24.0, batch_size=3, splitting_ratio=(1.0, 0.0, 0.0))
        noise, constraint = BatchNoise(), MSEConstraint()
    graph = qewton.Graph()
    graph.connect(loader.output_ports[0], noise.input_ports[0])
    graph.connect(noise.output_ports[0], model.input_ports[0])
    graph.connect(model.output_ports[0], constraint.input_1)
    graph.connect(loader.output_ports[1], constraint.input_2)
    seen: list = []

    def recording(step):
        def evaluated(value):
            seen.append((step, float(value if not isinstance(value, tuple) else value[0])))
            return value
        return evaluated

    def torch_step(optimizer, closure, _step=torch.optim.LBFGS.step):
        evaluated = recording(len({s for s, _ in seen}))
        return _step(optimizer, lambda: evaluated(closure()))

    def shared_update(optimizer, x, loss_and_grad, _update=SharedLBFGS.update):
        evaluated = recording(len({s for s, _ in seen}))
        return _update(optimizer, x, lambda flat: evaluated(loss_and_grad(flat)))

    monkeypatch.setattr(torch.optim.LBFGS, "step", torch_step)
    monkeypatch.setattr(SharedLBFGS, "update", shared_update)
    device = qewton.cuda(0) if torch.cuda.is_available() else qewton.cpu
    GraphBasedTrainer([phase], [graph], [constraint], save_path=str(tmp_path), enable_logging=False,
                      compile=True, device=device).run(show_progress=False)
    _assert_one_per_step(seen)
