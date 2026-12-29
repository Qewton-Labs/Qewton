"""What a trainer evaluates in which phase: a validation goes through all
validation data, each constraint counting the batches of its own; and the
phases a constraint names."""

import numpy as np
import pytest
from backend_registry import DL_BACKENDS

from qewton.algorithms import FCN
from qewton.backends import use_backend
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config.variables import Variable
from qewton.constraints import MSEConstraint, PINNConstraint
from qewton.data import ArrayLikeDataSet, DataLoader, RandomUniformSampler
from qewton.geometries import Interval
from qewton.graphs import Graph
from qewton.optim import ALWAYS, SGD, CSVLogger, EvaluationPhase, GraphBasedTrainer, OptimizationPhase
from qewton.optim.base import phases_of

TRAIN, VALIDATION, TEST, PREDICT = (EvaluationPhase[n] for n in ("TRAIN", "VALIDATION", "TEST", "PREDICT"))
X, U = Variable("x", 1), Variable("u", 1)


def _loader(backend, samples=46, validation_batch_size=None, validation=0.5, seed=0) -> DataLoader:
    values = np.random.default_rng(seed).random((2, samples, 1)).astype("float32")
    return DataLoader(
        ArrayLikeDataSet(
            [backend.build_tensor(v) for v in values],
            [DataConfiguration(BatchAxes(samples), FeatureAxes(v)) for v in (X, U)],
        ),
        5,
        splitting_ratio=(1.0 - validation, validation, 0.0),
        validation_batch_size=validation_batch_size,
        shuffle_seed=0,
    )


def _fit(graph, loader, network, **kwargs) -> MSEConstraint:
    """A constraint fitting `network` to the data of `loader`, in `graph`."""
    constraint = MSEConstraint(**kwargs)
    graph.connect(loader.output_ports[0], network.input_ports[0])
    graph.connect(network.output_ports[0], constraint.input_ports[0])
    graph.connect(loader.output_ports[1], constraint.input_ports[1])
    return constraint


def _validated(graphs, constraints, **kwargs) -> list[dict[str, float]]:
    """The losses of four validations of a training that changes nothing."""
    trainer = GraphBasedTrainer(
        OptimizationPhase(SGD(), 0.0, 4), graphs, constraints, validation_interval=1, log_interval=1, **kwargs
    )
    trainer.run(show_progress=False)
    return [entry.losses[VALIDATION] for entry in trainer.train_state.history]


def _loss_of_all(loader, network) -> float:
    """The mean squared error over the whole validation split at once."""
    order = loader.samples_in(VALIDATION)
    to_numpy = loader.backend.to_numpy
    x, u = (np.asarray(to_numpy(data))[order] for data in loader.data_set.load_complete_data())
    return float(np.mean((np.asarray(to_numpy(network(loader.backend.build_tensor(x)))) - u) ** 2))


@pytest.mark.parametrize("compile", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("batch_size", [None, 1, 9, 23], ids=lambda size: f"batches-of-{size or 5}")
@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda backend: backend.__name__)
def test_a_validation_gives_the_loss_over_all_validation_data(backend, batch_size, compile):
    with use_backend(backend):
        loader, network, graph = _loader(backend, validation_batch_size=batch_size), FCN(X, 4, U, 1), Graph()
        constraint = _fit(graph, loader, network, name="mse")
        losses = [loss["mse"] for loss in _validated([graph], [constraint], compile=compile)]
        assert losses == pytest.approx([_loss_of_all(loader, network)] * 4, rel=1e-4)


@pytest.mark.parametrize("graphs", [1, 2], ids=["one-graph", "a-graph-each"])
def test_each_constraint_counts_the_batches_of_its_own_data(graphs):
    """Two loaders of 4 and 3 validation batches (5, 5, 5, 5 and 5, 5, 2
    samples) for one network: the second starts most validations in the
    middle of its samples."""
    backend = DL_BACKENDS[0]
    with use_backend(backend):
        network = FCN(X, 4, U, 1)
        loaders = _loader(backend, samples=40), _loader(backend, samples=24, seed=1)
        used = [Graph() for _ in range(graphs)]
        constraints = [
            _fit(graph, loader, model, name=name)
            for graph, loader, model, name in zip(used * 2, loaders, (network, network.copy()), "ab")
        ]
        (first, *others) = _validated(used, constraints)
        assert first == pytest.approx({n: _loss_of_all(l, network) for n, l in zip("ab", loaders)}, rel=1e-4)
        assert all(other == pytest.approx(first, rel=1e-6) for other in others)


def test_a_validation_on_sampled_points_runs_once(monkeypatch):
    network = FCN(X, 4, U, 1)
    sampler = RandomUniformSampler(Interval(X, 0.0, 1.0), 7)
    constraint, graph = PINNConstraint(lambda u: u, name="points"), Graph()
    graph.connect(sampler, network)
    graph.connect(network.output_ports[0], constraint.input_ports[0])
    runs, run = [], Graph.run
    monkeypatch.setattr(Graph, "run", lambda self, mode, **kwargs: (runs.append(mode), run(self, mode, **kwargs)))
    losses = [loss["points"] for loss in _validated([graph], [constraint])]
    assert runs.count(VALIDATION) == 4
    assert len(set(losses)) == 4  # new points each time


#: phases a constraint names -> those the trainer evaluates it in (data for
#: training and validation, but none for tests)
NAMED = {
    "always": (ALWAYS, [VALIDATION, TRAIN]),
    "training": (TRAIN, [TRAIN]),
    "validation": (VALIDATION, [VALIDATION]),
    "both": ({VALIDATION, TRAIN}, [VALIDATION, TRAIN]),
    "none": ((), []),
}


@pytest.mark.parametrize("phases, evaluated", NAMED.values(), ids=NAMED)
def test_a_constraint_is_evaluated_in_the_phases_it_names(phases, evaluated):
    backend = DL_BACKENDS[0]
    with use_backend(backend):
        loader, network, graph = _loader(backend), FCN(X, 4, U, 1), Graph()
        objective = _fit(graph, loader, network, name="objective")
        metric = MSEConstraint(name="metric", evaluated_in_mode=phases)
        graph.connect(network.output_ports[0], metric.input_ports[0])
        graph.connect(loader.output_ports[1], metric.input_ports[1])
        trainer = GraphBasedTrainer(OptimizationPhase(SGD(), 0.0, 1), [graph], [objective])
        assert trainer.phases_evaluating(metric) == evaluated


@pytest.mark.parametrize("phases", [VALIDATION, (TRAIN, VALIDATION)], ids=["alone", "among-others"])
def test_a_named_phase_without_data_raises(phases):
    backend = DL_BACKENDS[0]
    with use_backend(backend):
        loader, network, graph = _loader(backend, validation=0.0), FCN(X, 4, U, 1), Graph()
        objective = _fit(graph, loader, network, name="objective")
        metric = MSEConstraint(name="metric", evaluated_in_mode=phases)
        graph.connect(network.output_ports[0], metric.input_ports[0])
        graph.connect(loader.output_ports[1], metric.input_ports[1])
        with pytest.raises(ValueError, match="metric is evaluated in VALIDATION, but the data"):
            GraphBasedTrainer(OptimizationPhase(SGD(), 0.0, 1), [graph], [objective])


def test_an_objective_not_evaluated_in_training_is_refused():
    with pytest.raises(AssertionError, match="Train objective metric is evaluated in"):
        GraphBasedTrainer(
            OptimizationPhase(SGD(), 0.0, 1), [], [MSEConstraint(name="metric", evaluated_in_mode=(VALIDATION, TEST))]
        )


def test_several_phases_are_kept_once_in_order():
    assert phases_of(PREDICT) == (PREDICT,)
    assert phases_of([VALIDATION, TRAIN, VALIDATION]) == (TRAIN, VALIDATION)
    assert phases_of(ALWAYS) == ALWAYS == tuple(EvaluationPhase)


def test_a_logger_writes_the_losses_of_its_phases(tmp_path):
    backend = DL_BACKENDS[0]
    logged = {ALWAYS: {"train/mse", "train/total", "validation/mse"}, TRAIN: {"train/mse", "train/total"}, (VALIDATION, TEST): {"validation/mse"}}
    with use_backend(backend):
        for index, (phases, columns) in enumerate(logged.items()):
            graph = Graph()
            constraint = _fit(graph, _loader(backend), FCN(X, 4, U, 1), name="mse")
            logger = CSVLogger(f"log_{index}", log_phase=phases)
            _validated([graph], [constraint], callbacks=[logger], save_path=str(tmp_path / str(index)))
            header = logger.path.read_text().splitlines()[0].split(",")
            assert set(header) == {"iteration", *columns}


@pytest.mark.parametrize(
    "value, phases", [(0, (TRAIN,)), (2, (VALIDATION,)), (3, ALWAYS)], ids=["train", "validation", "always"]
)
def test_a_constraint_of_an_older_file_keeps_its_phases(value, phases):
    """Files of version 4 hold one phase, 3 for all of them."""
    constraint = MSEConstraint()
    constraint.evaluated_in_mode = EvaluationPhase(value)
    constraint.upgrade(4)
    assert constraint.evaluated_in_mode == phases
