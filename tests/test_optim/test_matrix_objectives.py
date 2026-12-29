"""What a training optimizes: the sum of its objectives times their
weights, in every backend, optimizer and way to compile. Other constraints
are recorded and change nothing."""

import numpy as np
import pytest
from backend_registry import DL_BACKENDS
from host_nodes import NoRule

from qewton.algorithms import FCN
from qewton.backends import use_backend
from qewton.backends.numpy.base import NumPyBackend
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config.variables import Variable
from qewton.constraints import MSEConstraint, PINNConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.graphs import Graph
from qewton.optim import LBFGS, Adam, Compilation, CSVLogger, EvaluationPhase, GraphBasedTrainer, OptimizationPhase

TRAIN, VALIDATION = EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION
X, U = Variable("x", 1), Variable("u", 1)
#: A short history: JAX compiles the default one of L-BFGS for half a minute.
OPTIONS = {Adam: {}, LBFGS: {"history_size": 5}}
SAMPLES = np.random.default_rng(0).random((2, 24, 1)).astype("float32")


def _loader(backend) -> DataLoader:
    return DataLoader(
        ArrayLikeDataSet(
            [backend.build_tensor(values) for values in SAMPLES],
            [DataConfiguration(BatchAxes(24), FeatureAxes(v)) for v in (X, U)],
        ),
        12,
        splitting_ratio=(0.5, 0.5, 0.0),
        shuffle_seed=0,
    )


def _network(backend) -> FCN:
    """A network with the same parameters every time."""
    network = FCN(X, 4, U, 1)
    network.setup()
    rng = np.random.default_rng(1)
    values = [
        backend.param.initialize(backend.build_tensor(rng.standard_normal(tuple(v.shape)).astype("float32")))
        for v in network.trainable_parameters.values()
    ]
    network.trainable_parameters.assign(values)
    return network


def _objective(graph, loader, network, **kwargs) -> MSEConstraint:
    """A constraint fitting `network` to the data of `loader`."""
    constraint = MSEConstraint(**kwargs)
    graph.connect(loader.output_ports[0], network.input_ports[0])
    graph.connect(network.output_ports[0], constraint.input_ports[0])
    graph.connect(loader.output_ports[1], constraint.input_ports[1])
    return constraint


def _trained(backend, optimizer, compile, metric: str | None, weight: float = 1.0, **kwargs):
    """A trainer after 4 steps on an objective, and the parameter values.
    With a `metric` that would pull the network to 3, of a large weight: in
    the graph of the objective (``"shared"``), there after a node in NumPy
    without a derivative (``"host node"``), in a graph of its own
    (``"own"``) or none."""
    loader, network, graph = _loader(backend), _network(backend), Graph()
    graphs = [graph]
    objective = _objective(graph, loader, network, name="objective", weight=weight)
    if metric is not None:
        model = network
        if metric == "own":
            model, graph = network.copy(), Graph()
            graphs.append(graph)
            graph.connect(loader.output_ports[0], model.input_ports[0])
        constraint = PINNConstraint(lambda u: u - 3.0, name="metric", weight=100.0)
        if metric == "host node":
            model = NoRule(NumPyBackend)
            graph.connect(network.output_ports[0], model.input_ports[0], convert=True)
        graph.connect(model.output_ports[0], constraint.input_ports[0], convert=True)
    trainer = GraphBasedTrainer(
        OptimizationPhase(optimizer(), 0.05, 4, optimizer_args=OPTIONS[optimizer]), graphs, [objective],
        compile=compile, log_interval=1, validation_interval=1, **kwargs,
    )
    trainer.run(show_progress=False)
    to_numpy = network.backend.to_numpy
    return trainer, [np.array(to_numpy(v)) for v in network.trainable_parameters.values()]


@pytest.mark.parametrize("metric", ["shared", "own", "host node"])
@pytest.mark.parametrize("compile", list(Compilation), ids=lambda compile: compile.name)
@pytest.mark.parametrize("optimizer", OPTIONS)
@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda backend: backend.__name__)
def test_a_constraint_that_is_no_objective_changes_nothing(backend, optimizer, compile, metric):
    with use_backend(backend):
        trainer, parameters = _trained(backend, optimizer, compile, metric)
        # a node in NumPy may keep the step from being compiled as a whole
        alone, expected = _trained(backend, optimizer, trainer.training_step.compilation, None)
    for value, other in zip(parameters, expected, strict=True):
        np.testing.assert_allclose(value, other, rtol=1e-5, atol=1e-6)
    history, history_alone = trainer.train_state.history, alone.train_state.history
    assert len(history) == 4
    for entry, entry_alone in zip(history, history_alone, strict=True):
        assert entry.total == pytest.approx(entry_alone.total, rel=1e-4)
        for phase in (TRAIN, VALIDATION):  # both are recorded in both
            assert set(entry.losses[phase]) == {"objective", "metric"}
            assert entry.losses[phase]["metric"] > 0
            assert entry.losses[phase]["objective"] == pytest.approx(entry_alone.losses[phase]["objective"], rel=1e-4)


@pytest.mark.parametrize("optimizer", OPTIONS)
@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda backend: backend.__name__)
def test_the_weight_is_in_the_total_only(backend, optimizer):
    """Before the first step both weights give the same losses."""
    with use_backend(backend):
        (plain, _), (weighted, _) = (
            _trained(backend, optimizer, Compilation.NONE, "shared", weight=w) for w in (1.0, 10.0)
        )
    if optimizer is Adam:  # L-BFGS records its last evaluation
        assert weighted.train_state.history[0].losses[TRAIN] == pytest.approx(plain.train_state.history[0].losses[TRAIN])
    for trainer, weight in ((plain, 1.0), (weighted, 10.0)):
        for entry in trainer.train_state.history:
            assert entry.total == pytest.approx(weight * entry.losses[TRAIN]["objective"], rel=1e-5)
        assert trainer.train_state.total_train_loss == pytest.approx(entry.total)


def test_logs_hold_the_metric_and_the_total(tmp_path):
    backend, logger = DL_BACKENDS[0], CSVLogger("log")
    with use_backend(backend):
        _trained(backend, Adam, Compilation.NONE, "shared", callbacks=[logger], save_path=str(tmp_path / "run"))
    columns = logger.path.read_text().splitlines()[0].split(",")
    recorded = {f"{phase}/{name}" for phase in ("train", "validation") for name in ("objective", "metric")}
    assert set(columns) == {"iteration", "train/total", *recorded}


def test_a_constraint_does_not_take_the_name_of_the_total():
    backend = DL_BACKENDS[0]
    with use_backend(backend):
        loader, network, graph = _loader(backend), _network(backend), Graph()
        objective = _objective(graph, loader, network, name="total")
        GraphBasedTrainer(OptimizationPhase(Adam(), 0.05, 1), [graph], [objective])
    assert objective.name == "total_2"
