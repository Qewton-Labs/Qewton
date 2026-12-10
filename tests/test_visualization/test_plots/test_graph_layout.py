import pytest

from qewton.graphs.graphs import Graph
from qewton.visualization.plots.graph import routing
from qewton.visualization.plots.graph.layout import GraphLayout
from qewton.visualization.plots.graph.result import NodeCategory
from qewton.visualization.text_outlines import text_width
from qewton.visualization.themes import Theme


def _box_overlaps(a, b) -> bool:
    al, ar, ab, at = a.x - a.width / 2, a.x + a.width / 2, a.y - a.height / 2, a.y + a.height / 2
    bl, br, bb, bt = b.x - b.width / 2, b.x + b.width / 2, b.y - b.height / 2, b.y + b.height / 2
    return al < br - 1e-9 and bl < ar - 1e-9 and ab < bt - 1e-9 and bb < at - 1e-9


class TestGraphLayoutCompute:
    def test_requires_a_sorted_graph(self):
        with pytest.raises(AssertionError, match="sorted"):
            GraphLayout.compute(Graph())

    def test_collapsed_composite_is_a_single_box_per_node(self, simple_graph):
        result = GraphLayout.compute(simple_graph, depth=0)
        assert len(result.nodes) == 3  # Source, fcn, Loss
        assert len(result.clusters) == 0
        labels = {n.label for n in result.nodes}
        assert labels == {"Source", "fcn", "Loss"}

    def test_expanded_composite_produces_a_cluster_and_no_interface_boxes(self, simple_graph):
        """Regression: composite ports used to render as separate small
        boxes labeled 'fcn (in)'/'fcn (out)' - now they're just circles on
        the cluster's own boundary, no extra NodeLayout at all."""
        result = GraphLayout.compute(simple_graph, depth=1)
        assert len(result.clusters) == 1
        assert not any("(in)" in n.label or "(out)" in n.label for n in result.nodes)
        # inner FCN chain: linear, Tanh, linear, Tanh, linear
        inner_labels = [n.label for n in result.nodes if n.label != "Source" and n.label != "Loss"]
        assert inner_labels.count("linear") == 3
        assert inner_labels.count("Tanh") == 2

    @pytest.mark.parametrize("depth", [0, 1, 2, 3])
    def test_no_node_boxes_overlap_at_any_depth(self, simple_graph, depth):
        result = GraphLayout.compute(simple_graph, depth=depth)
        nodes = result.nodes
        for i, a in enumerate(nodes):
            for b in nodes[i + 1 :]:
                assert not _box_overlaps(a, b), f"{a.label!r} overlaps {b.label!r} at depth={depth}"

    def test_expanded_cluster_fully_contains_its_nested_clusters(self, simple_graph):
        """Regression: a rank's height used to come from leaf-only sizing
        even when that rank's node was about to expand into a much taller
        nested cluster - the outer cluster then didn't vertically contain
        what was nested inside it."""
        result = GraphLayout.compute(simple_graph, depth=2)
        clusters = sorted(result.clusters, key=lambda c: (c.x1 - c.x0) * (c.y1 - c.y0), reverse=True)
        outer = clusters[0]
        for inner in clusters[1:]:
            if outer.x0 <= inner.x0 and inner.x1 <= outer.x1:  # inner belongs to outer's column
                assert outer.y0 <= inner.y0
                assert inner.y1 <= outer.y1

    def test_boundary_edges_into_and_out_of_an_expanded_composite_are_not_dropped(self, simple_graph):
        """Regression: Graph.connect_from_outside_of_graph's edge has
        from_port on the *outer* composite, which is never a member of the
        inner graph's own outgoing_edges - a naive outgoing_edges-only walk
        silently drops it. Only connect_to_outside_of_graph's edge (from_port
        on an *inner* node) was found the naive way."""
        collapsed = GraphLayout.compute(simple_graph, depth=0)
        expanded = GraphLayout.compute(simple_graph, depth=1)
        # collapsed: Source->fcn, fcn->Loss (2 edges)
        assert len(collapsed.edges) == 2
        # expanded: Source->fcn(in), fcn(in)->linear0, 4 internal chain edges,
        # linear4->fcn(out), fcn(out)->Loss = 8
        assert len(expanded.edges) == 8

    def test_edges_carry_the_dataconfiguration_axes_label(self, simple_graph):
        result = GraphLayout.compute(simple_graph, depth=0)
        assert any(edge.label for edge in result.edges)

    def test_edges_inside_a_composite_carry_the_configuration_of_its_place(self):
        from qewton.algorithms import FCN
        from qewton.config.variables import Variable
        from qewton.data.dataloaders.sampler.grid_sampler import GridSampler
        from qewton.geometries.continuous.domains_2d.rectangle import Rectangle

        X, U = Variable("x", 2), Variable("u", 1)
        model = FCN(in_neurons=X, hidden_neurons=4, out_neurons=U, n_hidden_layers=1)
        graph = Graph()
        graph.connect(GridSampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), 5), model)
        graph.setup()
        result = GraphLayout.compute(graph, depth=1)
        assert len(result.edges) > 2
        assert all("GeometryAxes([5])" in edge.label for edge in result.edges)

    def test_ports_are_flat_across_leaf_and_cluster_boundary_alike(self, simple_graph):
        collapsed = GraphLayout.compute(simple_graph, depth=0)
        expanded = GraphLayout.compute(simple_graph, depth=1)
        # every leaf node's ports show up in the flat list too
        assert len(collapsed.ports) >= len(collapsed.nodes)
        # the composite's own 2 ports (in fcn) still appear once expanded,
        # now anchored on the cluster boundary rather than an owning node
        assert len(expanded.ports) > len(collapsed.ports)


def _card_box(card):
    return (card.x - card.width / 2, card.y - card.height / 2, card.x + card.width / 2, card.y + card.height / 2)


def _text_box(text):
    width = text_width(text.text, text.size, text.style, text.small_caps)
    x0 = text.x - {"start": 0.0, "middle": 0.5, "end": 1.0}[text.anchor] * width
    return x0, text.y - text.size, x0 + width, text.y + 0.3 * text.size


def _inside(inner, outer) -> bool:
    return (
        outer[0] - 1e-9 <= inner[0]
        and inner[2] <= outer[2] + 1e-9
        and outer[1] - 1e-9 <= inner[1]
        and inner[3] <= outer[3] + 1e-9
    )


class TestCardsAndText:
    @pytest.mark.parametrize("depth", [0, 1])
    @pytest.mark.parametrize("names", [False, True])
    def test_every_text_lies_in_a_card(self, pinn_graph, depth, names):
        result = GraphLayout.compute(pinn_graph, depth=depth, show_port_names=names)
        cards = [_card_box(c) for c in (*result.nodes, *result.clusters)]
        assert result.texts
        for text in result.texts:
            assert any(_inside(_text_box(text), card) for card in cards), text.text

    def test_a_card_is_as_wide_as_its_title_not_wider_than_needed(self, pinn_graph):
        result = GraphLayout.compute(pinn_graph)
        widths = {n.label: n.width for n in result.nodes}
        # A short title gets the minimum width, a longer one more.
        assert widths["net"] < widths["sampler"]

    def test_port_names_stand_in_rows_below_the_title(self, pinn_graph):
        result = GraphLayout.compute(pinn_graph, show_port_names=True)
        laplace = next(n for n in result.nodes if n.label == "laplace")
        title = next(t for t in result.texts if t.text == "laplace")
        u, x = laplace.input_ports
        assert title.y > u.y > x.y  # y grows upward
        assert {t.text for t in result.texts} >= {"u", "x", "output_0"}

    def test_port_names_are_only_shown_on_request(self, pinn_graph):
        result = GraphLayout.compute(pinn_graph)
        assert {t.text for t in result.texts} == {n.label for n in result.nodes}

    def test_the_bounds_hold_every_card_and_edge(self, pinn_graph):
        result = GraphLayout.compute(pinn_graph, depth=1, show_configs=True)
        x0, x1, y0, y1 = result.bounds
        for card in (*result.nodes, *result.clusters):
            assert _inside(_card_box(card), (x0, y0, x1, y1))
        for edge in result.edges:
            for x, y in routing.sample_course(routing.course_through(edge.points)):
                assert x0 <= x <= x1 and y0 <= y <= y1


class TestPorts:
    @pytest.mark.parametrize("depth", [0, 1, 2])
    @pytest.mark.parametrize("names", [False, True])
    def test_every_notch_keeps_clear_of_the_corners_and_its_neighbours(self, pinn_graph, depth, names):
        """A notch reaching into a rounded corner, or into the next notch,
        breaks the card's outline."""
        theme = Theme()
        clearance = theme.card_corner_radius + theme.card_port_outer_radius
        result = GraphLayout.compute(pinn_graph, depth=depth, show_port_names=names)
        for card in (*result.nodes, *result.clusters):
            bottom, top = card.y - card.height / 2, card.y + card.height / 2
            for ports in (card.input_ports, card.output_ports):
                ys = sorted(port.y for port in ports)
                assert all(bottom + clearance <= y <= top - clearance for y in ys), card.label
                assert all(b - a >= 2 * theme.card_port_outer_radius for a, b in zip(ys, ys[1:]))

    def test_a_cluster_comes_before_the_clusters_inside_it(self, simple_graph):
        clusters = GraphLayout.compute(simple_graph, depth=2).clusters
        for i, outer in enumerate(clusters):
            for inner in clusters[i + 1 :]:
                assert not (inner.x0 <= outer.x0 and outer.x1 <= inner.x1 and inner.y0 <= outer.y0 and outer.y1 <= inner.y1)


class TestEdges:
    @pytest.mark.parametrize("depth", [0, 1])
    def test_no_edge_passes_through_a_card_other_than_its_own(self, pinn_graph, depth):
        result = GraphLayout.compute(pinn_graph, depth=depth)
        leaves = [_card_box(n) for n in result.nodes]
        for edge in result.edges:
            course = routing.course_through(edge.points)
            ends = [edge.points[0], edge.points[-1]]
            others = [
                box for box in leaves
                if not any(box[0] - 1e-9 <= x <= box[2] + 1e-9 and box[1] - 1e-9 <= y <= box[3] + 1e-9 for x, y in ends)
            ]
            assert not any(routing.course_crosses_box(course, box) for box in others)

    def test_the_edge_past_a_card_takes_a_detour(self, pinn_graph):
        result = GraphLayout.compute(pinn_graph)
        assert any(len(edge.points) > 2 for edge in result.edges)

    def test_labels_are_drawn_only_on_request_and_cover_no_card(self, pinn_graph):
        plain = GraphLayout.compute(pinn_graph)
        assert all(edge.label_box is None and not edge.label_texts for edge in plain.edges)
        labeled = GraphLayout.compute(pinn_graph, show_configs=True)
        cards = [_card_box(n) for n in labeled.nodes]
        boxes = [edge.label_box for edge in labeled.edges if edge.label_box is not None]
        assert boxes
        for box in boxes:
            assert not any(routing.boxes_overlap(box, card) for card in cards)
        for i, a in enumerate(boxes):
            assert not any(routing.boxes_overlap(a, b) for b in boxes[i + 1 :])


class TestNodeCategory:
    def test_nodes_without_a_category_of_their_own_are_models(self, simple_graph):
        result = GraphLayout.compute(simple_graph, depth=0)
        source = next(n for n in result.nodes if n.label == "Source")
        assert source.category is NodeCategory.MODEL

    def test_graphnode_composites_are_models(self, simple_graph):
        result = GraphLayout.compute(simple_graph, depth=0)
        fcn = next(n for n in result.nodes if n.label == "fcn")
        assert fcn.category is NodeCategory.MODEL

    def test_nested_graphnode_leaves_are_still_categorized_correctly(self, simple_graph):
        result = GraphLayout.compute(simple_graph, depth=2)
        functional_linear = next(n for n in result.nodes if n.label == "functional_linear")
        assert functional_linear.category is NodeCategory.MODEL
