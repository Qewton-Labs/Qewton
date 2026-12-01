"""The loss history of a training as a plot (loss_history_plot)."""

import math

import numpy as np
import pytest

from qewton.algorithms import FCN
from qewton.config import Variable
from qewton.constraints import PINNConstraint
from qewton.data.dataloaders.sampler.random_sampler import RandomUniformSampler
from qewton.equations import DirichletCondition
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


def _entry(iteration, **losses):
    return LogEntry(
        iteration=iteration, timestamp=0.0, losses={EvaluationPhase.TRAIN: losses}
    )


def _lines(layout):
    figure = Figure(layout, renderer=PlotlyRenderer(mathjax=False)).draw()
    return {trace.name: trace for trace in figure.data}, figure.layout


def test_a_line_per_objective_and_their_total_on_a_log_axis():
    history = [_entry(i, a=1.0 / (i + 1), b=2.0) for i in range(0, 30, 10)]
    lines, layout = _lines(loss_history_plot(history))
    assert list(lines) == ["a", "b", "total"]
    assert layout.yaxis.type == "log"
    assert layout.yaxis.title.text == "loss"
    total = [y for y in lines["total"].y if y is not None]
    np.testing.assert_allclose(sorted(set(total)), sorted({3.0, 2.0 + 1 / 11, 2.0 + 1 / 21}))


def test_one_objective_has_no_total():
    lines, _ = _lines(loss_history_plot([_entry(0, a=1.0), _entry(1, a=0.5)]))
    assert list(lines) == ["a"]


@pytest.mark.parametrize("bad", [None, math.nan, 0.0, -1.0, math.inf])
def test_losses_that_a_log_axis_cannot_show_are_left_out(bad):
    history = [_entry(0, a=1.0, b=1.0), _entry(1, a=bad, b=0.5), _entry(2, a=0.25, b=0.25)]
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


def test_a_trainer_plots_what_it_recorded():
    u, x = Variable("u", 1), Variable("x", 2)
    square = Rectangle(x, origin=[0.0, 0.0], width=1.0, height=1.0)
    model = FCN(in_neurons=x, hidden_neurons=4, out_neurons=u, n_hidden_layers=1)
    graph = Graph()
    sampler = RandomUniformSampler(square, n_points=8)
    constraint = PINNConstraint(residual=DirichletCondition(u, g=1.0))
    graph.connect(sampler, model)
    graph.connect(model, constraint.get_input_port("u"))
    trainer = GraphBasedTrainer(
        optimization_phases=[OptimizationPhase(optimizer=Adam(), lr=0.01, max_iterations=4)],
        graphs=[graph],
        training_objectives=[constraint],
        device="cpu",
        log_interval=1,
    )
    trainer.run(show_progress=False)
    assert len(trainer.train_state.history) == 4
    lines, _ = _lines(trainer.plot_history())
    assert list(lines) == [constraint.name]


def test_losses_that_barely_change_are_drawn():
    """Early in a training the losses may span no tick of the log axis (here
    3.38 to 3.42: no 1, 2 or 5 times a power of ten)."""
    history = [_entry(i, a=3.42 - 0.01 * i) for i in range(5)]
    lines, layout = _lines(loss_history_plot(history))
    assert list(lines) == ["a"]
    assert layout.yaxis.type == "log"
