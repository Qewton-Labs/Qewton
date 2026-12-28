"""The results table of a tuning (`TuneResultCollector`)."""

import csv
from pathlib import Path

import pytest
import torch

from qewton.algorithms import FCN
from qewton.analyzers import ModelParameterSizeCallback, TuningAnalyzer
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config.variables import Variable
from qewton.constraints import MSEConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.graphs import Graph
from qewton.optim import (
    ALWAYS,
    Adam,
    DiscreteHyperparameter,
    GraphBasedTrainer,
    GridSearchTuner,
    OptimizationPhase,
)
from qewton.optim.base import EvaluationPhase

#: phases of the objective -> its losses in the table: the network learns
#: the training targets 0, the validation targets are 1.
EXPECTED = {
    "always": (ALWAYS, {"validation/mse": 1.0, "train/mse": 0.0}),
    "training": (EvaluationPhase.TRAIN, {"train/mse": 0.0}),
}


def _tuner(save_path: str, mode=ALWAYS, callbacks=()) -> GridSearchTuner:
    """A tuning of the width of a network over two trials."""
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
        OptimizationPhase(Adam(), 0.01, 200),
        [graph],
        [constraint],
        callbacks=[make(network) for make in callbacks],
        validation_interval=1,
    )
    return GridSearchTuner(trainer, [constraint], trial_number=2, use_multiprocessing=False, save_path=save_path)


def _table(save_path: str) -> list[dict[str, str]]:
    with open(Path(save_path) / "results.csv") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize("mode, losses", EXPECTED.values(), ids=EXPECTED)
def test_the_table_has_a_column_per_phase_of_an_objective(mode, losses, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _tuner("tuned", mode).run()
    rows = _table("tuned")
    assert [row["width"] for row in rows] == ["4", "8"]
    assert [column for column in rows[0] if column.endswith("/mse")] == list(losses)
    for row in rows:
        assert {column: float(row[column]) for column in losses} == pytest.approx(losses, abs=0.1)
    # trials are ranked by the validation loss, if there is one
    assert list(TuningAnalyzer("tuned").metrics) == list(losses)


def test_every_tuning_writes_its_own_table(tmp_path, monkeypatch):
    """Two tuners made in one process, run in either order: each writes the
    columns and trials of its own."""
    monkeypatch.chdir(tmp_path)
    first = _tuner("first", callbacks=[lambda network: ModelParameterSizeCallback([network])])
    second = _tuner("second")
    second.run()
    first.run()
    assert [len(_table(name)) for name in ("first", "second")] == [2, 2]
    extra = set(_table("first")[0]) - set(_table("second")[0])
    assert extra == {"Parameter size [MB]"}
