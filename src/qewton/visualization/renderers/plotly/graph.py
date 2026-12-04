"""Plotly artist for computation-graph plots."""

from plotly import graph_objects as go

from qewton.visualization import text_outlines
from qewton.visualization.plots.graph import routing
from qewton.visualization.plots.graph.result import ClusterBox, NodeCategory
from qewton.visualization.renderers.base import Artist
from qewton.visualization.renderers.plotly import card_geometry as cg


class NodeLinkArtist(Artist):
    """Draws a GraphLayoutResult as beveled cards.

    Every :class:`~qewton.visualization.plots.graph.result.NodeLayout` and
    :class:`~qewton.visualization.plots.graph.result.ClusterBox` becomes a card
    (see :mod:`~qewton.visualization.renderers.plotly.card_geometry`) with
    one notch per port. Edges are drawn along their courses without
    arrowheads. Every text of the layout is drawn as glyph outlines in the
    axes of the cell (see :mod:`~qewton.visualization.text_outlines`), so
    it keeps its size relative to the cards on any figure size and zoom.

    Everything visible is a ``layout.shape``, each text one named by its
    text; three invisible-marker ``go.Scatter`` traces carry hover text for
    nodes, ports and edges, so the trace count stays 3 regardless of graph
    size. Shapes are stacked back to front: card bodies (clusters before
    nodes), texts on cards, edges, port dots and rings, edge end dots,
    edge labels.

    Cards take the theme's ``card_colors``, the clusters of unfolded nodes
    its ``frame_colors``. What lies on a card (a text, an edge label, the
    ring of a port on its border) is colored by the smallest card it lies
    on, so it fits a frame as well as the background.

    The artist hides the cell's axes: a graph's positions mean nothing to
    read off. The figure sizes the cell by the plot's pixels per unit.

    Args:
        trace_indices: Indices of the node, port and edge hover traces.
        shape_range: ``(start, count)`` of the artist's entries in
            ``layout.shapes``.

    Attributes:
        trace_indices (list of int): Indices of the hover traces.
        shape_range (tuple of int): Its entries in ``layout.shapes``.
    """

    def __init__(self, trace_indices, shape_range) -> None:
        self.trace_indices = trace_indices
        self.shape_range = shape_range

    @classmethod
    def create(cls, backend_figure, result, cell, theme) -> "NodeLinkArtist":
        """See :meth:`~qewton.visualization.renderers.base.Artist.create`."""
        shapes = cls._placed(backend_figure, result, cell, theme)
        shape_start = len(backend_figure.layout.shapes)
        backend_figure.layout.shapes = tuple(backend_figure.layout.shapes) + tuple(shapes)
        indices = []
        for trace in cls._traces(result, theme):
            indices.append(len(backend_figure.data))
            backend_figure.add_trace(trace, row=cell.row, col=cell.col)
        backend_figure.update_xaxes(visible=False, row=cell.row, col=cell.col)
        backend_figure.update_yaxes(visible=False, row=cell.row, col=cell.col)
        return cls(indices, (shape_start, len(shapes)))

    def update(self, backend_figure, result, cell, theme) -> None:
        """See :meth:`~qewton.visualization.renderers.base.Artist.update`."""
        shapes = self._placed(backend_figure, result, cell, theme)
        backend_figure.layout.shapes = _replaced(backend_figure.layout.shapes, self.shape_range, shapes)
        self.shape_range = (self.shape_range[0], len(shapes))
        for index, trace in zip(self.trace_indices, self._traces(result, theme)):
            properties = trace.to_plotly_json()
            properties.pop("type")
            backend_figure.data[index].update(properties, overwrite=True)

    def set_visible(self, backend_figure, visible: bool) -> None:
        """See :meth:`~qewton.visualization.renderers.base.Artist.set_visible`."""
        for index in self.trace_indices:
            backend_figure.data[index].visible = visible
        start, count = self.shape_range
        for entry in backend_figure.layout.shapes[start : start + count]:
            entry.visible = visible

    @classmethod
    def _placed(cls, backend_figure, result, cell, theme) -> list[dict]:
        # Shapes in the axes of the cell.
        subplot = backend_figure.get_subplot(cell.row, cell.col)
        refs = dict(
            xref=subplot.xaxis.plotly_name.replace("axis", ""),
            yref=subplot.yaxis.plotly_name.replace("axis", ""),
        )
        return [dict(shape, **refs) for shape in cls._shapes(result, theme)]

    @classmethod
    def _traces(cls, result, theme) -> list:
        return [
            cls._node_hover_trace(result, theme),
            cls._port_trace(result, theme),
            cls._edge_trace(result),
        ]

    @staticmethod
    def _colors(card, theme):
        """The CardColors of a card (a cluster's are its frame's); a
        category without colors of its own takes the model's."""
        palette = theme.frame_colors if isinstance(card, ClusterBox) else theme.card_colors
        return palette.get(card.category.value) or palette[NodeCategory.MODEL.value]

    @staticmethod
    def _under(x, y, cards, exclude=None):
        """The smallest card containing (x, y) other than `exclude`, or
        None if none does."""
        best, best_area = None, None
        for card in cards:
            if card is exclude:
                continue
            x0, x1 = card.x - card.width / 2, card.x + card.width / 2
            y0, y1 = card.y - card.height / 2, card.y + card.height / 2
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            area = card.width * card.height
            if best_area is None or area < best_area:
                best, best_area = card, area
        return best

    @classmethod
    def _surface_color(cls, x, y, cards, theme, exclude=None) -> str:
        """The fill of what lies under (x, y): the face of the smallest card
        containing it (other than `exclude`), else the background."""
        card = cls._under(x, y, cards, exclude)
        return theme.background_color if card is None else cls._colors(card, theme).face

    @classmethod
    def _shapes(cls, layout, theme) -> list[dict]:
        shapes = []
        cards = (*layout.clusters, *layout.nodes)
        # Wired output ports get a halo ring. An edge starts exactly at its
        # port's anchor (GraphLayout reuses the same values).
        wired_from = {tuple(edge.points[0]) for edge in layout.edges}

        # Plotly draws shapes in list order, so layers are built back to
        # front: card bodies (clusters first, so their inner nodes draw on
        # top), the texts on cards, wires, port marks, edge labels.
        for card in cards:
            shapes += cls._card_body_shapes(card, theme)
        for text in layout.texts:
            card = cls._under(text.x, text.y, cards)
            if card is None:
                color = theme.text_color
            else:
                colors = cls._colors(card, theme)
                color = colors.title if text.title else colors.text
            if (shape := cls._text_shape(text, color)) is not None:
                shapes.append(shape)
        for edge in layout.edges:
            shapes.append(cls._edge_shape(edge, theme))
        for card in cards:
            shapes += cls._card_port_dot_shapes(card, cards, theme, wired_from)
        inner = theme.card_port_inner_radius
        for edge in layout.edges:
            x, y = edge.points[-1]
            shapes.append(
                dict(
                    type="circle", x0=x - inner, y0=y - inner, x1=x + inner, y1=y + inner,
                    fillcolor=theme.line_color, line=dict(width=0), layer="above",
                )
            )
        for edge in layout.edges:
            if edge.label_box is None:
                continue
            x0, y0, x1, y1 = edge.label_box
            card = cls._under((x0 + x1) / 2, (y0 + y1) / 2, cards)
            colors = None if card is None else cls._colors(card, theme)
            shapes.append(
                dict(
                    type="rect", x0=x0, y0=y0, x1=x1, y1=y1, layer="above",
                    fillcolor=theme.background_color if colors is None else colors.face,
                    line=dict(width=0),
                )
            )
            color = theme.text_color if colors is None else colors.text
            for text in edge.label_texts:
                if (shape := cls._text_shape(text, color)) is not None:
                    shapes.append(shape)
            for frame in edge.label_frames:
                line = dict(color=color, width=theme.card_line_width, dash="dot" if frame.dashed else "solid")
                shapes.append(dict(type="path", path=cls._frame_path(frame), line=line, layer="above"))
        return shapes

    @staticmethod
    def _frame_path(frame) -> str:
        """The frame of one axes of an edge label, with slightly rounded
        corners, open where its tag interrupts the top line."""
        x0, bottom, x1, top = frame.box
        r = 0.1 * (top - bottom)
        corners = (
            f"L{x1 - r:.4f},{top:.4f}Q{x1:.4f},{top:.4f} {x1:.4f},{top - r:.4f}"
            f"L{x1:.4f},{bottom + r:.4f}Q{x1:.4f},{bottom:.4f} {x1 - r:.4f},{bottom:.4f}"
            f"L{x0 + r:.4f},{bottom:.4f}Q{x0:.4f},{bottom:.4f} {x0:.4f},{bottom + r:.4f}"
            f"L{x0:.4f},{top - r:.4f}Q{x0:.4f},{top:.4f} {x0 + r:.4f},{top:.4f}"
        )
        if frame.gap is None:
            return f"M{x0 + r:.4f},{top:.4f}{corners}Z"
        start, end = frame.gap
        return f"M{end:.4f},{top:.4f}{corners}L{start:.4f},{top:.4f}"

    @staticmethod
    def _text_shape(text, color) -> dict | None:
        """A text as one path shape of its glyph outlines, named by the
        text; None for text without glyphs."""
        path = text_outlines.outline(text.text, text.style, text.small_caps).svg_path(
            text.x, text.y, text.size, text.anchor
        )
        if not path:
            return None
        return dict(
            type="path", path=path, name=text.text, fillcolor=color, line=dict(width=0), layer="above"
        )

    @classmethod
    def _card_body_shapes(cls, node, theme):
        """The card body without port dots: back polygon (body color),
        front polygon (face color) and crease lines, all stroked in the
        card's line color."""
        x0 = node.x - node.width / 2
        y0 = node.y - node.height / 2
        colors = cls._colors(node, theme)
        outline_color = colors.line

        r, outer = theme.card_corner_radius, theme.card_port_outer_radius
        left_notches = [cg.Notch(cy=p.y, r=outer) for p in node.input_ports]
        right_notches = [cg.Notch(cy=p.y, r=outer) for p in node.output_ports]

        back_poly, back_registry = cg.build_back_polygon(
            x0, y0, node.width, node.height, r, left_notches, right_notches, theme.card_depth, 20
        )
        front_registry: dict = {}
        front_poly = cg.build_flat_polygon(
            x0, y0, node.width, node.height, r, left_notches, right_notches, 20, registry=front_registry
        )

        shapes = [
            dict(
                type="path", path=cg.path_from_poly(back_poly, back_registry, True), fillcolor=colors.body,
                line=dict(color=outline_color, width=theme.card_line_width), layer="above",
            ),
            dict(
                type="path", path=cg.path_from_poly(front_poly, front_registry, True), fillcolor=colors.face,
                line=dict(color=outline_color, width=theme.card_line_width), layer="above",
            ),
        ]
        for cx1, cy1, cx2, cy2 in cg.build_crease_lines(
            x0, y0, node.width, node.height, r, left_notches, right_notches, theme.card_depth
        ):
            shapes.append(
                dict(
                    type="path", path=f"M {cx1:.2f} {cy1:.2f} L {cx2:.2f} {cy2:.2f}",
                    line=dict(color=outline_color, width=theme.card_line_width), layer="above",
                )
            )
        return shapes

    @classmethod
    def _card_port_dot_shapes(cls, node, cards, theme, wired_from):
        """Dots and halo rings of a card's output ports. A ring (filled
        like the surface the card lies on, stroked in theme.line_color) is
        drawn for wired ports and every constraint port, a dot in the
        card's port and line colors for every non-constraint port."""
        colors = cls._colors(node, theme)
        shapes = []
        is_constraint = node.category is NodeCategory.CONSTRAINT
        for port in node.output_ports:
            is_wired = (port.x, port.y) in wired_from
            if is_constraint or is_wired:
                ring = theme.card_port_ring_radius
                surface = cls._surface_color(port.x, port.y, cards, theme, exclude=node)
                shapes.append(
                    dict(
                        type="circle", x0=port.x - ring, y0=port.y - ring, x1=port.x + ring, y1=port.y + ring,
                        fillcolor=surface, line=dict(color=theme.line_color, width=theme.card_line_width),
                        layer="above",
                    )
                )
            if not is_constraint:
                inner = theme.card_port_inner_radius
                shapes.append(
                    dict(
                        type="circle", x0=port.x - inner, y0=port.y - inner, x1=port.x + inner, y1=port.y + inner,
                        fillcolor=colors.port, line=dict(color=colors.line, width=theme.card_line_width),
                        layer="above",
                    )
                )
        return shapes

    @staticmethod
    def _edge_shape(edge, theme) -> dict:
        """An edge's wire along its course, without arrowhead - a shape,
        not a trace line, so it can be layered between card bodies and
        port dots."""
        course = routing.course_through(edge.points)
        (sx, sy) = course[0][0]
        path = f"M {sx:.4f},{sy:.4f}" + "".join(
            " C " + " ".join(f"{x:.4f},{y:.4f}" for x, y in piece[1:]) for piece in course
        )
        return dict(
            type="path", path=path, line=dict(color=theme.line_color, width=theme.card_line_width), layer="above"
        )

    @staticmethod
    def _hover_colors(colors) -> dict:
        """A hover label in the colors of the cards, one per point."""
        return dict(
            bgcolor=[c.face for c in colors],
            bordercolor=[c.line for c in colors],
            font=dict(color=[c.text for c in colors]),
        )

    @classmethod
    def _node_hover_trace(cls, layout, theme):
        return go.Scatter(
            x=[n.x for n in layout.nodes],
            y=[n.y for n in layout.nodes],
            mode="markers",
            marker=dict(size=[max(n.width, n.height) * 35 for n in layout.nodes], opacity=0),
            hovertext=[
                f"{n.label} ({n.kind})" + (f"<br>{n.hover}" if n.hover else "") for n in layout.nodes
            ],
            hoverinfo="text",
            hoverlabel=cls._hover_colors([cls._colors(n, theme) for n in layout.nodes]),
            showlegend=False,
        )

    @classmethod
    def _port_trace(cls, layout, theme):
        # Invisible hover carrier; the visible port marks are shapes. A
        # port's hover label has the colors of its card.
        owners = {
            id(port): card
            for card in (*layout.nodes, *layout.clusters)
            for port in card.input_ports + card.output_ports
        }
        default = theme.card_colors[NodeCategory.MODEL.value]
        colors = [
            cls._colors(owners[id(p)], theme) if id(p) in owners else default for p in layout.ports
        ]
        return go.Scatter(
            x=[p.x for p in layout.ports],
            y=[p.y for p in layout.ports],
            mode="markers",
            marker=dict(size=16, opacity=0),
            hovertext=[f"{p.name} ({'in' if p.is_input else 'out'})" for p in layout.ports],
            hoverinfo="text",
            hoverlabel=cls._hover_colors(colors),
            showlegend=False,
        )

    @staticmethod
    def _edge_trace(layout):
        # Invisible hover carrier sampled along each wire; the visible wire
        # is a shape. Edges belong to no single card, so their hover label
        # is black on white.
        xs, ys, hovertext = [], [], []
        for edge in layout.edges:
            for x, y in routing.sample_course(routing.course_through(edge.points), samples=12):
                xs.append(x)
                ys.append(y)
                hovertext.append(edge.label)
        return go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            marker=dict(size=10, opacity=0),
            hovertext=hovertext,
            hoverinfo="text",
            hoverlabel=dict(bgcolor="#ffffff", font=dict(color="#000000")),
            showlegend=False,
        )


def _replaced(entries, entry_range, new) -> tuple:
    # `entries` with the range of an artist replaced by `new`.
    start, count = entry_range
    entries = list(entries)
    entries[start : start + count] = new
    return tuple(entries)
