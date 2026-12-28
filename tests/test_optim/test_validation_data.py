"""The data a validation evaluates: one batch, so the trainer warns where
the validation samples do not fit into one."""

import warnings

import pytest
import torch

from qewton.algorithms import FCN
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config.variables import Variable
from qewton.constraints import MSEConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.graphs import Graph
from qewton.optim import SGD, GraphBasedTrainer, OptimizationPhase
from qewton.optim.base import EvaluationPhase

ALWAYS, TRAIN = EvaluationPhase.ALWAYS, EvaluationPhase.TRAIN

#: case -> (share of the 40 samples to validate on, validation batch size,
#: phases of the constraint, number of batches the warning names)
CASES = {
    "several-batches": (0.5, None, ALWAYS, 4),
    "a-smaller-last-batch": (0.5, 15, ALWAYS, 2),
    "one-batch": (0.5, 20, ALWAYS, None),
    "no-validation-data": (0.0, None, ALWAYS, None),
    "no-validation": (0.5, None, TRAIN, None),
}


@pytest.mark.parametrize("share, batch_size, mode, batches", CASES.values(), ids=CASES)
def test_a_validation_on_a_part_of_the_data_warns(share, batch_size, mode, batches):
    x, u = Variable("x", 1), Variable("u", 1)
    loader = DataLoader(
        ArrayLikeDataSet(
            [torch.rand(40, 1), torch.rand(40, 1)],
            [DataConfiguration(BatchAxes(40), FeatureAxes(v)) for v in (x, u)],
        ),
        5,
        splitting_ratio=(1.0 - share, share, 0.0),
        validation_batch_size=batch_size,
    )
    network, constraint, graph = FCN(x, 4, u, 1), MSEConstraint(evaluated_in_mode=mode), Graph()
    graph.connect(loader.output_ports[0], network.input_ports[0])
    graph.connect(network.output_ports[0], constraint.input_ports[0])
    graph.connect(loader.output_ports[1], constraint.input_ports[1])
    trainer = GraphBasedTrainer(OptimizationPhase(SGD(), 0.1, 1), [graph], [constraint])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.run(show_progress=False)
    messages = [str(w.message) for w in caught if "A validation evaluates" in str(w.message)]
    assert len(messages) == (batches is not None)
    assert batches is None or f"its {batches} validation batches" in messages[0]
