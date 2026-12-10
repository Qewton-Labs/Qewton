import importlib.util

import pytest

from qewton.visualization.figure import Figure
from qewton.visualization.layout import Overlay, Row
from qewton.visualization.plots.graph import GraphPlot
from qewton.visualization.plots.graph.layout import PIXELS_PER_UNIT, GraphLayout
from qewton.visualization.plots.graph.result import NodeCategory
from qewton.visualization.renderers.plotly import PlotlyRenderer
from qewton.visualization.themes import DARK_THEME, LIGHT_THEME


#: Drawing the cards of a graph needs the optional shapely package.
needs_shapely = pytest.mark.skipif(
    importlib.util.find_spec("shapely") is None, reason="needs shapely"
)


class TestGraphPlot:
    def test_a_graph_has_no_controls_and_one_result(self, simple_graph):
        plot = GraphPlot(simple_graph, show_port_names=True)
        assert plot.controls == []
        (result,) = plot.evaluate()
        assert "output_0" in {text.text for text in result.texts}

    @needs_shapely
    @pytest.mark.parametrize("show_configs", [False, True])
    def test_configs_show_on_hover_and_on_the_edges_on_request(self, simple_graph, show_configs):
        plot = GraphPlot(simple_graph, show_configs=show_configs)
        (result,) = plot.evaluate()
        labels = {edge.label for edge in result.edges if edge.label}
        label_texts = {text.text for edge in result.edges for text in edge.label_texts}
        backend_figure = Figure(plot).draw()
        edge_trace = backend_figure.data[2]
        texts = {shape.name for shape in backend_figure.layout.shapes}
        assert labels and labels <= set(edge_trace.hovertext)
        assert bool(label_texts) is show_configs
        assert label_texts <= texts

    @needs_shapely
    def test_texts_are_outlines_in_the_cell_not_annotations(self, simple_graph):
        """Text drawn in points would not grow with the cards; outlines in
        the cell's units do, on any figure size and zoom."""
        backend_figure = Figure(GraphPlot(simple_graph)).draw()
        assert not backend_figure.layout.annotations
        named = {shape.name: shape for shape in backend_figure.layout.shapes if shape.name}
        assert set(named) == {"Source", "fcn", "Loss"}
        assert all(shape.type == "path" and shape.xref == "x" for shape in named.values())

    @needs_shapely
    @pytest.mark.parametrize("theme", [LIGHT_THEME, DARK_THEME])
    def test_cards_and_their_texts_take_the_colors_of_their_category(self, simple_graph, theme):
        backend_figure = Figure(GraphPlot(simple_graph), renderer=PlotlyRenderer(theme=theme)).draw()
        colors = theme.card_colors[NodeCategory.MODEL.value]
        title = next(shape for shape in backend_figure.layout.shapes if shape.name == "fcn")
        assert title.fillcolor == colors.title
        fills = {shape.fillcolor for shape in backend_figure.layout.shapes}
        assert {colors.face, colors.body} <= fills

    def test_the_dark_theme_draws_dark_cards_in_their_category_color(self):
        for category, colors in DARK_THEME.card_colors.items():
            light = LIGHT_THEME.card_colors[category]
            assert colors.line == colors.title == light.face
            assert colors.body == DARK_THEME.background_color

    @needs_shapely
    def test_the_cell_takes_the_natural_size_of_the_graph(self, simple_graph):
        small = Figure(GraphPlot(simple_graph, depth=0)).draw()
        large = Figure(GraphPlot(simple_graph, depth=1)).draw()
        assert large.layout.width > small.layout.width
        # Cards and text are as large in both: the units are drawn alike.
        for figure, depth in ((small, 0), (large, 1)):
            x0, x1, _, _ = GraphPlot(simple_graph, depth=depth).evaluate()[0].bounds
            span = figure.layout.xaxis.domain[1] - figure.layout.xaxis.domain[0]
            assert span * figure.layout.width / (x1 - x0) == pytest.approx(PIXELS_PER_UNIT, rel=0.02)

    @needs_shapely
    def test_a_graph_is_drawn_with_hidden_axes(self, simple_graph):
        backend_figure = Figure(GraphPlot(simple_graph)).draw()
        assert backend_figure.layout.xaxis.visible is False
        assert backend_figure.layout.yaxis.visible is False

    @needs_shapely
    def test_draws_exactly_three_traces_regardless_of_depth(self, simple_graph):
        for depth in (0, 1, 2):
            backend_figure = Figure(GraphPlot(simple_graph, depth=depth)).draw()
            assert len(backend_figure.data) == 3  # node-hover, port, edge

    @needs_shapely
    def test_redraw_does_not_duplicate_traces_shapes_or_annotations(self, simple_graph):
        fig = Figure(GraphPlot(simple_graph, depth=1))
        backend_figure = fig.draw()
        n_traces = len(backend_figure.data)
        n_shapes = len(backend_figure.layout.shapes)
        n_annotations = len(backend_figure.layout.annotations)
        fig.draw()
        assert len(backend_figure.data) == n_traces
        assert len(backend_figure.layout.shapes) == n_shapes
        assert len(backend_figure.layout.annotations) == n_annotations

    @needs_shapely
    def test_two_graphplots_in_one_figure_do_not_clobber_each_others_shapes(self, simple_graph):
        fig = Figure(Row(GraphPlot(simple_graph, depth=0), GraphPlot(simple_graph, depth=1)))
        backend_figure = fig.draw()
        assert len(backend_figure.data) == 6  # 3 traces each
        fig.draw()
        assert len(backend_figure.data) == 6

    @needs_shapely
    def test_shapes_and_texts_lie_in_the_axes_of_their_cell(self, simple_graph):
        fig = Figure(Row(GraphPlot(simple_graph), GraphPlot(simple_graph)))
        backend_figure = fig.draw()
        refs = {shape.xref for shape in backend_figure.layout.shapes}
        assert refs == {"x", "x2"}

    @pytest.mark.parametrize("theme", [LIGHT_THEME, DARK_THEME])
    def test_node_categories_are_visually_distinct(self, theme):
        """Constraint, data and model cards must be told apart at a glance -
        whatever the theme's actual colors are."""
        looks = {
            (colors.face, colors.line)
            for card in (theme.card_colors, theme.frame_colors)
            for colors in (card[category.value] for category in NodeCategory)
        }
        assert len(looks) == 6

    @needs_shapely
    @pytest.mark.parametrize("depth", [0, 1])
    def test_every_port_is_hoverable_with_its_name_and_direction(self, simple_graph, depth):
        layout = GraphLayout.compute(simple_graph, depth=depth)
        backend_figure = Figure(GraphPlot(simple_graph, depth=depth)).draw()
        port_trace = backend_figure.data[1]
        assert len(port_trace.x) == len(layout.ports) > 0
        assert all(
            text.endswith("(in)") or text.endswith("(out)") for text in port_trace.hovertext
        )

    @needs_shapely
    def test_hover_text_includes_kind(self, simple_graph):
        backend_figure = Figure(GraphPlot(simple_graph, depth=0)).draw()
        node_trace = backend_figure.data[0]
        assert any("FCN" in text for text in node_trace.hovertext)


def test_a_graph_is_one_artist_in_a_figure(simple_graph):
    from recording_renderer import RecordingRenderer

    backend = Figure(GraphPlot(simple_graph), renderer=RecordingRenderer()).draw()
    (artist,) = backend["artists"]
    assert artist.result.nodes
