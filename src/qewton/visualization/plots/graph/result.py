"""The result of a :class:`~qewton.visualization.plots.graph.GraphPlot`:
:class:`GraphLayoutResult` and its parts, the placed cards, ports, edges,
clusters and texts of a graph's layout, in a plot's coordinates (y
growing upward).
"""

from dataclasses import dataclass, field
from enum import Enum

from qewton.visualization.plots.result import Result


class NodeCategory(Enum):
    """What a node of a computation graph is, for its colors; the value
    names its colors in the theme (``Theme.card_colors``,
    ``Theme.frame_colors``).

    Attributes:
        DATA: A data source, e.g. a data loader or sampler.
        MODEL: A model, algorithm or any other node.
        CONSTRAINT: A loss or residual.
    """

    DATA = "datanode"
    MODEL = "graphnode"
    CONSTRAINT = "constraint"


@dataclass
class PortLayout:
    """One port's anchor point in a graph layout.

    A leaf node's port sits on its node box's edge; an expanded composite's
    own port sits directly on its :class:`ClusterBox` boundary. Input ports
    are on the left, output ports on the right.

    Args:
        name: Port name.
        x: Anchor x position.
        y: Anchor y position.
        is_input: Whether this is an input port.
        show_label: Whether the port's name is drawn (as a
            :class:`TextLayout` of the result).
    """

    name: str
    x: float
    y: float
    is_input: bool = True
    show_label: bool = True


@dataclass
class TextLayout:
    """One placed text of a graph layout, drawn as glyph outlines in the
    layout's units (see :mod:`~qewton.visualization.text_outlines`), so it
    keeps its size relative to the cards.

    Args:
        text: The text.
        x: Horizontal position of the anchor.
        y: Baseline.
        size: Font size in layout units.
        style: ``"roman"``, ``"mono"`` or ``"math"`` (TeX source).
        small_caps: Whether lowercase letters are small capitals.
        anchor: Which part of the text is at `x`: ``"start"``,
            ``"middle"`` or ``"end"``.
        title: Whether it is part of a card's title, colored as one.
    """

    text: str
    x: float
    y: float
    size: float
    style: str = "roman"
    small_caps: bool = False
    anchor: str = "start"
    title: bool = False


@dataclass
class LabelFrame:
    """The thin frame around one axes of an edge's configuration label.

    Args:
        box: ``(x0, y0, x1, y1)``, the top at ``y1``.
        dashed: Whether the frame is dashed (an ellipsis, any number of
            axes).
        gap: ``(x0, x1)`` where the axes' tag interrupts the top line, or
            None for a frame without a tag.
    """

    box: tuple[float, float, float, float]
    dashed: bool = False
    gap: tuple[float, float] | None = None


@dataclass
class NodeLayout:
    """One drawn node box in a graph layout.

    Used for leaf nodes and collapsed composites; an expanded composite is
    drawn as a :class:`ClusterBox` instead.

    Args:
        label: Node title.
        kind: Class name of the node, shown in hover text.
        category: What the node is, for its colors.
        x: Center x of the box.
        y: Center y of the box.
        width: Width of the box.
        height: Height of the box.
        input_ports: The node's ports on its left edge.
        output_ports: The node's ports on its right edge.
        hover: Extra hover text.
    """

    label: str
    kind: str
    category: NodeCategory
    x: float
    y: float
    width: float
    height: float
    input_ports: list[PortLayout]
    output_ports: list[PortLayout]
    hover: str = ""


@dataclass
class ClusterBox:
    """The card drawn around an expanded composite node's contents.

    Sized to contain the inner nodes and edges, with the composite's own
    ports on its left and right boundary and its title in a corner.

    Args:
        label: Cluster title, the composite's name.
        kind: Class name of the composite.
        category: What the composite is, as for a collapsed
            :class:`NodeLayout`.
        x0: X coordinate of the first corner of the rectangle.
        y0: Y coordinate of the first corner of the rectangle.
        x1: X coordinate of the opposite corner of the rectangle.
        y1: Y coordinate of the opposite corner of the rectangle.
        input_ports: The composite's own ports on the left boundary.
        output_ports: The composite's own ports on the right boundary.

    Attributes:
        x (float): Center x of the rectangle.
        y (float): Center y of the rectangle.
        width (float): Width of the rectangle.
        height (float): Height of the rectangle.
    """

    label: str
    kind: str
    category: NodeCategory
    x0: float
    y0: float
    x1: float
    y1: float
    input_ports: list[PortLayout]
    output_ports: list[PortLayout]

    @property
    def x(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def y(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass
class EdgeLayout:
    """One drawn edge between two ports.

    Args:
        points: The output port, the waypoints of a detour around cards
            (none for the direct course) and the input port; the course
            through them is
            :func:`~qewton.visualization.plots.graph.routing.course_through`.
        label: Edge label (the source port's data configuration axes), or
            empty.
        label_box: ``(x0, y0, x1, y1)`` of the label's background if the
            label is drawn, else None.
        label_frames: One frame per axes of the drawn label.
        label_texts: The drawn label's texts: the tags and sizes of its
            axes and the ``×`` between them.
    """

    points: list[tuple[float, float]]
    label: str = ""
    label_box: tuple[float, float, float, float] | None = None
    label_frames: list[LabelFrame] = field(default_factory=list)
    label_texts: list[TextLayout] = field(default_factory=list)


@dataclass(kw_only=True)
class GraphLayoutResult(Result):
    """Renderer-agnostic layout of a graph, the result of a
    :class:`~qewton.visualization.plots.graph.GraphPlot`.

    All entries are already positioned in one global frame, including the
    contents of expanded composites, so the lists are flat. Node colors
    come from ``category`` via the theme.

    Args:
        nodes: Every drawn node box.
        ports: Every port, both those of leaf nodes and the boundary ports of
            expanded composites.
        edges: Every drawn edge.
        clusters: The outline of every expanded composite, each before
            the clusters inside it.
        texts: The titles and port names on the cards; edge labels are
            their edges'.
        bounds: ``(x0, x1, y0, y1)`` around everything drawn, with a
            margin.

    See Also:
        :meth:`~qewton.visualization.plots.graph.layout.GraphLayout.compute`
    """

    nodes: list[NodeLayout]
    ports: list[PortLayout]
    edges: list[EdgeLayout]
    clusters: list[ClusterBox]
    texts: list[TextLayout]
    bounds: tuple[float, float, float, float]
