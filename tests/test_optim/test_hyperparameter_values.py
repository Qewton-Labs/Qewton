"""Setting hyperparameters of a training (`Trainer.set_hyperparameter`,
`copied_with`) and tuning them: they are told apart by identity, however
they are named."""

import csv
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from qewton.algorithms import FCN
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config.variables import Variable
from qewton.constraints import MSEConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.graphs import Graph
from qewton.graphs.nodes import NodeState
from qewton.optim import (
    LBFGS,
    Adam,
    ContinuousHyperparameter,
    DiscreteHyperparameter,
    GraphBasedTrainer,
    GridSearchTuner,
    OptimizationPhase,
    RandomSearchTuner,
)

X, H, U = Variable("x", 1), Variable("h", 3), Variable("u", 1)


def _trainer(learning_rates=(1e-3, 1.0), widths=(4, 4)) -> tuple[GraphBasedTrainer, tuple[FCN, FCN]]:
    """A training of two networks in a row by Adam, then L-BFGS, and the
    networks."""
    loader = DataLoader(
        ArrayLikeDataSet(
            [torch.rand(8, 1), torch.rand(8, 1)],
            [DataConfiguration(BatchAxes(8), FeatureAxes(v)) for v in (X, U)],
        ),
        4,
    )
    networks = FCN(X, widths[0], H, 1), FCN(H, widths[1], U, 1)
    constraint, graph = MSEConstraint(name="mse"), Graph()
    graph.connect(loader.output_ports[0], networks[0].input_ports[0])
    graph.connect(*networks)
    graph.connect(networks[1].output_ports[0], constraint.input_ports[0])
    graph.connect(loader.output_ports[1], constraint.input_ports[1])
    phases = [OptimizationPhase(opt, lr, 1) for opt, lr in zip((Adam(), LBFGS()), learning_rates)]
    return GraphBasedTrainer(phases, [graph], [constraint]), networks


def _rate(grid=0):
    return ContinuousHyperparameter((1e-4, 1.0), 1e-3, default_grid=grid)


def _rates(trainer) -> list[float]:
    return [phase.lr.value for phase in trainer.optimization_phases]


def test_only_the_given_one_of_a_name_is_set():
    trainer, _ = _trainer()
    first, second = (phase.lr for phase in trainer.optimization_phases)
    assert first.name == second.name
    trainer.set_hyperparameter({second: 0.5})
    assert _rates(trainer) == [1e-3, 0.5]


def test_one_used_twice_is_set_for_both():
    rate = _rate()
    trainer, _ = _trainer((rate, rate))
    trainer.set_hyperparameter({rate: 0.5})
    assert _rates(trainer) == [0.5, 0.5]


def test_the_nodes_using_it_are_built_again():
    """Also one that uses it in an operation; the others keep their
    parameters."""
    width = DiscreteHyperparameter((2, 8), 4)
    for widths, states in (
        ((width, 4), (NodeState.UNINITIALIZED, NodeState.INITIALIZED)),
        ((4, width * 2), (NodeState.INITIALIZED, NodeState.UNINITIALIZED)),
    ):
        trainer, networks = _trainer(widths=widths)
        for network in networks:
            network.set_state(NodeState.INITIALIZED)
        trainer.set_hyperparameter({width: 6})
        assert tuple(network.state for network in networks) == states


#: What `set_hyperparameter` does not take for a learning rate.
REJECTED = {
    "its name": lambda rate: rate.name,
    "a copy of it": deepcopy,
    "that of another training": lambda rate: _trainer()[0].optimization_phases[0].lr,
}


@pytest.mark.parametrize("key_of", REJECTED.values(), ids=REJECTED)
def test_what_is_no_hyperparameter_of_the_training_is_refused(key_of):
    trainer, _ = _trainer()
    first, second = (phase.lr for phase in trainer.optimization_phases)
    with pytest.raises(ValueError, match="'Learning Rate' is not a hyperparameter of this training"):
        trainer.set_hyperparameter({second: 0.5, key_of(first): 0.5})
    assert _rates(trainer) == [1e-3, 1.0]  # nothing is set


def test_a_copy_has_the_values_and_the_trainer_keeps_its_own():
    trainer, _ = _trainer()
    copied = trainer.copied_with({trainer.optimization_phases[1].lr: 0.5})
    assert (_rates(copied), _rates(trainer)) == ([1e-3, 0.5], [1e-3, 1.0])


def _table() -> list[dict[str, str]]:
    (path,) = Path("tuned").rglob("results.csv")
    with open(path) as file:
        return list(csv.DictReader(file))


def _conditional():
    """A training of two tuned learning rates of one name, the second tuned
    only while the first is above 0.01."""
    first = _rate([1e-3, 0.1])
    second = ContinuousHyperparameter((1e-4, 1.0), 1.0, default_grid=[0.2, 0.3], active_when=first > 0.01)
    trainer, _ = _trainer((first, second))
    return trainer


@pytest.mark.parametrize(
    "processes", [False, pytest.param(True, marks=pytest.mark.slow)], ids=["in-turn", "in-processes"]
)
def test_a_tuning_tells_hyperparameters_of_one_name_apart(processes, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trainer = _conditional()
    GridSearchTuner(
        trainer, trainer.training_objectives, trial_number=4, use_multiprocessing=processes, save_path="tuned"
    ).run()
    rows = sorted((row["Learning Rate"], row["Learning Rate_2"]) for row in _table())
    assert rows == [("0.001", ""), ("0.001", ""), ("0.1", "0.2"), ("0.1", "0.3")]
    assert all(row["train/mse"] for row in _table())  # every trial ran


def test_a_hyperparameter_used_in_operations_only_is_tuned(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    width = DiscreteHyperparameter((2, 8), 4, default_grid=[2, 8], name="width")
    trainer, _ = _trainer(widths=(width * 2, (width + 1) * 3))
    sizes, run = [], GraphBasedTrainer.run

    def watched(self, *args, **kwargs):
        run(self, *args, **kwargs)
        sizes.append(sorted({v.shape[0] for v in self.trainable_parameters.values()}))

    monkeypatch.setattr(GraphBasedTrainer, "run", watched)
    GridSearchTuner(
        trainer, trainer.training_objectives, trial_number=2, use_multiprocessing=False, save_path="tuned"
    ).run()
    assert [row["width"] for row in _table()] == ["2", "8"]
    assert [{4, 9} <= set(sizes[0]), {16, 27} <= set(sizes[1])] == [True, True]  # hidden neurons


@pytest.mark.parametrize("tuner", ["random", "optuna"])
def test_trials_drawn_at_random_follow_the_condition(tuner, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trainer = _conditional()
    options = {"trial_number": 6, "use_multiprocessing": False, "save_path": "tuned"}
    if tuner == "random":
        search = RandomSearchTuner(trainer, trainer.training_objectives, **options)
    else:
        optuna = pytest.importorskip("optuna")
        from qewton.optim.tuner import OptunaTuner

        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        search = OptunaTuner(trainer, trainer.training_objectives, study, **options)
    search.run()
    rows = _table()
    assert len(rows) == 6
    for row in rows:
        assert (float(row["Learning Rate"]) > 0.01) == (row["Learning Rate_2"] != "")
