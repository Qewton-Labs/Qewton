"""The results table of a tuning (`TuneResultCollector`)."""

import csv
from pathlib import Path

import pytest
import torch

from qewton.algorithms import FCN
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config.variables import Variable
from qewton.constraints import MSEConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.graphs import Graph
from qewton.optim import (
    Adam,
    DiscreteHyperparameter,
    GraphBasedTrainer,
    GridSearchTuner,
    OptimizationPhase,
)
from qewton.optim.base import EvaluationPhase

#: phases of the objective -> its loss in the table: the network learns the
#: training targets 0, the validation targets are 1.
EXPECTED = {EvaluationPhase.ALWAYS: 1.0, EvaluationPhase.TRAIN: 0.0}


@pytest.mark.parametrize("mode", EXPECTED, ids=lambda mode: mode.name)
def test_the_table_lists_the_validation_loss_where_there_is_one(mode, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x, u = Variable("x", 1), Variable("u", 1)
    target = torch.cat([torch.zeros(20, 1), torch.ones(20, 1)])
    loader = DataLoader(
        ArrayLikeDataSet(
            [target * 0, target],
            [DataConfiguration(BatchAxes(40), FeatureAxes(v)) for v in (x, u)],
        ),
        20,
        splitting_ratio=(0.5, 0.5, 0.0),
        shuffle_data=False,
    )
    width = DiscreteHyperparameter((4, 8), 4, default_grid=[4, 8], name="width")
    network = FCN(x, width, u, 1)
    constraint = MSEConstraint(name="mse", evaluated_in_mode=mode)
    graph = Graph()
    graph.connect(loader.output_ports[0], network.input_ports[0])
    graph.connect(network.output_ports[0], constraint.input_ports[0])
    graph.connect(loader.output_ports[1], constraint.input_ports[1])
    trainer = GraphBasedTrainer(
        OptimizationPhase(Adam(), 0.01, 200), [graph], [constraint], validation_interval=1
    )
    GridSearchTuner(
        trainer, [constraint], trial_number=2, use_multiprocessing=False, save_path="tuned"
    ).run()
    (table,) = Path("tuned").rglob("*.csv")
    with open(table) as file:
        rows = list(csv.DictReader(file))
    assert [row["width"] for row in rows] == ["4", "8"]
    assert [float(row["mse"]) for row in rows] == pytest.approx([EXPECTED[mode]] * 2, abs=0.1)
