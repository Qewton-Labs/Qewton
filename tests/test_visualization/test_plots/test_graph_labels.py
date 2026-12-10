"""The configuration labels of a graph plot's edges (`plots.graph.labels`)."""

import pytest

from qewton.config.axes import Axes, BatchAxes, EllipsisAxes, FeatureAxes, GeometryAxes
from qewton.config.variables import Variable
from qewton.visualization.plots.graph.labels import (
    AxesPart,
    label_parts,
    label_size,
    place_label,
)
from qewton.visualization.text_outlines import MATH, outline


class _Configuration:
    def __init__(self, *axes):
        self.axes = axes


@pytest.mark.parametrize(
    "axes, part",
    [
        (GeometryAxes(shape=(16,)), AxesPart(r"\Omega", "16")),
        (FeatureAxes(shape=(2,)), AxesPart(r"\mathcal{F}", "2")),
        (BatchAxes(8), AxesPart(r"\mathcal{B}", "8")),
        (FeatureAxes(Variable("x", 2)), AxesPart("x", "2")),
        (FeatureAxes(Variable("x", 1) * Variable("t", 1)), AxesPart("(x, t)", "2")),
        (FeatureAxes(shape=(None,)), AxesPart(r"\mathcal{F}", "?")),
        (Axes(3, 4), AxesPart(None, r"3\,\times\,4")),
        (EllipsisAxes(), AxesPart(None, r"\cdots", dashed=True)),
    ],
)
def test_each_axes_is_a_frame_tagged_by_what_it_is_about(axes, part):
    assert label_parts(_Configuration(axes)) == [part]


def test_a_variable_name_that_is_no_formula_is_set_in_typewriter_letters():
    (part,) = label_parts(_Configuration(FeatureAxes(Variable("u_{x", 1))))
    assert part.tag == r"\mathtt{u\_\{x}"
    assert outline(part.tag, MATH).width > 0


def test_the_frames_lie_in_the_label_side_by_side_with_their_tags_in_the_top_line():
    parts = label_parts(_Configuration(GeometryAxes(shape=(16,)), FeatureAxes(shape=(2,))))
    width, height = label_size(parts, 0.1)
    frames, texts = place_label(parts, 1.0, 2.0, 0.1)
    assert len(frames) == 2
    (a0, ay0, a1, ay1), (b0, _, b1, _) = frames[0].box, frames[1].box
    assert 1.0 < a0 < a1 < b0 < b1 < 1.0 + width
    assert 2.0 < ay0 < ay1 < 2.0 + height
    for frame in frames:
        start, end = frame.gap
        assert frame.box[0] < start < end < frame.box[2]
    assert [t.text for t in texts] == [r"\Omega", "16", r"\times", r"\mathcal{F}", "2"]
    assert all(t.style == MATH for t in texts)
