"""TableLine: a line through the rows of a table in the order of x."""

import numpy as np
import pytest

from qewton.visualization import Figure, Selector, TableLine
from qewton.visualization.plots.result import LineResult
from qewton.visualization.renderers import PlotlyRenderer


def _table():
    return {
        "epoch": np.array([2.0, 0.0, 1.0]),
        "loss": np.array([0.1, 1.0, 0.5]),
        "error": np.array([3.0, 9.0, 4.0]),
    }


def test_the_line_joins_the_rows_in_the_order_of_x():
    (result,) = TableLine(_table(), x="epoch", y="loss").evaluate()
    assert isinstance(result, LineResult)
    joined = [tuple(result.positions[i]) for i in result.segments.ravel()]
    assert joined == [(0.0, 1.0), (1.0, 0.5), (1.0, 0.5), (2.0, 0.1)]


def test_a_log_column_is_drawn_by_its_logarithm():
    (result,) = TableLine(_table(), x="epoch", y="loss", log_columns=["loss"]).evaluate()
    np.testing.assert_allclose(result.positions[:, 1], np.log10([0.1, 1.0, 0.5]))


def test_a_color_column_colors_it_along_its_length():
    (result,) = TableLine(_table(), x="epoch", y="loss", color="error").evaluate()
    np.testing.assert_allclose(result.values, [3.0, 9.0, 4.0])


def test_a_selector_chooses_the_drawn_column():
    choice = Selector(["loss", "error"])
    plot = TableLine(_table(), x="epoch", y=choice)
    choice.state = 1
    (result,) = plot.evaluate()
    np.testing.assert_allclose(result.positions[:, 1], [3.0, 9.0, 4.0])


def test_unknown_columns_raise():
    with pytest.raises(ValueError, match="are no columns"):
        TableLine(_table(), x="epoch", y="accuracy")


@pytest.mark.parametrize("rows", [0, 1])
def test_too_few_rows_draw_no_segment(rows):
    table = {"epoch": np.arange(rows, dtype=float), "loss": np.ones(rows)}
    (result,) = TableLine(table, x="epoch", y="loss").evaluate()
    assert result.segments.shape == (0, 2)


def test_plotly_draws_it_as_a_named_line():
    figure = Figure(
        TableLine(_table(), x="epoch", y="loss", label="training"),
        renderer=PlotlyRenderer(mathjax=False),
    )
    (trace,) = figure.draw().data
    assert trace.name == "training"
    assert trace.mode == "lines"
