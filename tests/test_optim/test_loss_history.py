"""The loss history of a training as a plot (loss_history_plot)."""

import math

import numpy as np
import pytest

from qewton.algorithms import FCN
from qewton.config import Variable
from qewton.constraints import PINNConstraint
from qewton.data.dataloaders.sampler.random_sampler import RandomUniformSampler
from qewton.geometries.continuous.domains_2d.rectangle import Rectangle
from qewton.graphs import Graph
from qewton.optim import (
    Adam,
    EvaluationPhase,
    GraphBasedTrainer,
    OptimizationPhase,
    loss_history_plot,
)
from qewton.optim.trainer.training_controllers import LogEntry
from qewton.visualization import Figure
from qewton.visualization.renderers import PlotlyRenderer


def _entry(iteration, total=None, **losses):
    return LogEntry(
        iteration=iteration, timestamp=0.0, losses={EvaluationPhase.TRAIN: losses}, total=total
    )


def _lines(layout):
    figure = Figure(layout, renderer=PlotlyRenderer(mathjax=False)).draw()
    return {trace.name: trace for trace in figure.data}, figure.layout


def test_a_line_per_constraint_and_the_total_on_a_log_axis():
    history = [_entry(i, total=1.0 + 1 / (i + 1), a=1.0 / (i + 1), b=2.0) for i in range(0, 30, 10)]
    lines, layout = _lines(loss_history_plot(history))
    assert list(lines) == ["a", "b", "total"]
    assert layout.yaxis.type == "log"
    assert layout.yaxis.title.text == "loss"
    total = [y for y in lines["total"].y if y is not None]
    np.testing.assert_allclose(sorted(set(total)), sorted({2.0, 1.0 + 1 / 11, 1.0 + 1 / 21}))


@pytest.mark.parametrize("weight, lines", [(1.0, ["a"]), (10.0, ["a", "total"])])
def test_one_constraint_has_a_total_where_it_differs(weight, lines):
    history = [_entry(i, total=weight * loss, a=loss) for i, loss in enumerate((1.0, 0.5))]
    assert list(_lines(loss_history_plot(history))[0]) == lines


@pytest.mark.parametrize("bad", [None, math.nan, 0.0, -1.0, math.inf])
def test_losses_that_a_log_axis_cannot_show_are_left_out(bad):
    history = [
        _entry(0, total=2.0, a=1.0, b=1.0),
        _entry(1, total=bad, a=bad, b=0.5),
        _entry(2, total=0.5, a=0.25, b=0.25),
    ]
    lines, _ = _lines(loss_history_plot(history))
    assert {x for x in lines["a"].x if x is not None} == {0.0, 2.0}
    assert {x for x in lines["total"].x if x is not None} == {0.0, 2.0}
    assert {x for x in lines["b"].x if x is not None} == {0.0, 1.0, 2.0}


def test_an_empty_history_gives_an_empty_titled_plot():
    layout = loss_history_plot([])
    assert layout.plots == []
    assert layout.title == "No losses recorded"


def test_another_phase_is_drawn_when_asked_for():
    entry = LogEntry(
        iteration=0,
        timestamp=0.0,
        losses={EvaluationPhase.TRAIN: {"a": 1.0}, EvaluationPhase.VALIDATION: {"v": 2.0}},
    )
    lines, _ = _lines(loss_history_plot([entry], EvaluationPhase.VALIDATION))
    assert list(lines) == ["v"]


def test_losses_that_barely_change_are_drawn():
    """Early in a training the losses may span no tick of the log axis (here
    3.38 to 3.42: no 1, 2 or 5 times a power of ten)."""
    history = [_entry(i, total=3.42 - 0.01 * i, a=3.42 - 0.01 * i) for i in range(5)]
    lines, layout = _lines(loss_history_plot(history))
    assert list(lines) == ["a"]
    assert layout.yaxis.type == "log"
