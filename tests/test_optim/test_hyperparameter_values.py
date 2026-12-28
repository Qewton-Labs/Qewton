"""Setting hyperparameters of a training by name, as a trial does
(`Trainer.set_hyperparameter`): a name stands for one hyperparameter, for
the only tuned one if several have it."""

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
    OptimizationPhase,
)

X, H, U = Variable("x", 1), Variable("h", 3), Variable("u", 1)


def _trainer(learning_rates, widths) -> GraphBasedTrainer:
    """A training of two networks in a row by Adam, then L-BFGS."""
    loader = DataLoader(
        ArrayLikeDataSet(
            [torch.rand(8, 1), torch.rand(8, 1)],
            [DataConfiguration(BatchAxes(8), FeatureAxes(v)) for v in (X, U)],
        ),
        4,
    )
    first, second = FCN(X, widths[0], H, 1), FCN(H, widths[1], U, 1)
    constraint, graph = MSEConstraint(), Graph()
    graph.connect(loader.output_ports[0], first.input_ports[0])
    graph.connect(first, second)
    graph.connect(second.output_ports[0], constraint.input_ports[0])
    graph.connect(loader.output_ports[1], constraint.input_ports[1])
    phases = [OptimizationPhase(opt, lr, 1) for opt, lr in zip((Adam(), LBFGS()), learning_rates)]
    trainer = GraphBasedTrainer(phases, [graph], [constraint])
    trainer.networks = (first, second)
    return trainer


def _tuned_rate():
    return ContinuousHyperparameter((1e-4, 1e-2), 1e-3)


def test_a_name_stands_for_the_tuned_one_of_several():
    trainer = _trainer((_tuned_rate(), 1.0), (4, 4))
    trainer.set_hyperparameter({"Learning Rate": 5e-3})
    assert [phase.lr.value for phase in trainer.optimization_phases] == [5e-3, 1.0]


def test_only_the_node_of_the_tuned_one_is_built_again():
    trainer = _trainer((1e-3, 1.0), (DiscreteHyperparameter((2, 8), 4), 4))
    first, second = trainer.networks
    for network in trainer.networks:
        network.set_state(NodeState.INITIALIZED)
    trainer.set_hyperparameter({"FCN Hidden Neurons": 6})
    assert (first.hidden_neurons.value, second.hidden_neurons.value) == (6, 4)
    assert (first.state, second.state) == (NodeState.UNINITIALIZED, NodeState.INITIALIZED)


@pytest.mark.parametrize(
    "rates", [(1e-3, 1.0), (_tuned_rate(), _tuned_rate())], ids=["none-tuned", "both-tuned"]
)
def test_a_name_that_leaves_open_which_one_is_refused(rates):
    trainer = _trainer(rates, (4, 4))
    before = [phase.lr.value for phase in trainer.optimization_phases]
    with pytest.raises(ValueError, match="'Learning Rate'.*names of their own"):
        trainer.set_hyperparameter({"Max Iterations of none": 3, "Learning Rate": 5e-3})
    assert [phase.lr.value for phase in trainer.optimization_phases] == before


def test_one_hyperparameter_used_twice_is_set_for_both():
    rate = _tuned_rate()
    trainer = _trainer((rate, rate), (4, 4))
    trainer.set_hyperparameter({"Learning Rate": 5e-3})
    assert [phase.lr.value for phase in trainer.optimization_phases] == [5e-3, 5e-3]
