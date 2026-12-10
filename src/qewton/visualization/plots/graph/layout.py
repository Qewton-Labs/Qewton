"""Renderer-agnostic layered layout of a computation graph for
:class:`~qewton.visualization.plots.graph.GraphPlot`."""

from dataclasses import dataclass, field

from qewton.constraints.base import Constraint
from qewton.data.dataloaders.base import DataNode
from qewton.graphs.control_nodes.graph_node import GraphNode
from qewton.visualization import text_outlines as text
from qewton.visualization.plots.graph import labels, routing
from qewton.visualization.plots.graph.result import (
    ClusterBox,
    EdgeLayout,
    GraphLayoutResult,
    NodeCategory,
    NodeLayout,
    PortLayout,
    TextLayout,
)

# Sizes in layout units. Text is drawn in these units too, so the cards fit
# their text at any figure size.
#: Pixels per layout unit the cell of a graph plot is drawn at.
PIXELS_PER_UNIT = 110.0
#: Font size of card and cluster titles (small capitals).
TITLE_SIZE = 0.12
#: Font size of port names and of a cluster's class name (typewriter).
PORT_NAME_SIZE = 0.095
#: Font size of the sizes in edge labels (see `labels`).
EDGE_LABEL_SIZE = 0.09
#: Room between a card's border and its text, clear of the port notches.
CARD_PADDING = 0.15
CARD_MIN_WIDTH = 0.6
#: Height of the title row of a card whose ports are named in rows below.
TITLE_ROW = 0.3
#: Distance between neighbouring ports of one side, room for their notches
#: (twice the themes' notch radius 0.096) with a gap between.
PORT_ROW = 0.22
#: Distance from a card's top or bottom to its nearest port, so the port's
#: notch keeps clear of the rounded corner (the themes' corner radius 0.12
#: plus notch radius 0.096).
PORT_CLEARANCE = 0.22
#: Gap between the names of an input and an output in one row.
PORT_NAME_GAP = 0.12
COLUMN_GAP = 0.6
ROW_GAP = 0.35
#: Room between a cluster's border and its content.
CLUSTER_PADDING = 0.22
#: Height of a cluster's title row, above its content.
CLUSTER_TITLE_ROW = 0.3
#: Room between a cluster's own ports and its content.
CLUSTER_GAP = 0.45
#: Height of the names of a cluster's own ports above their ports.
CLUSTER_NAME_RISE = 0.1
#: Margin of the plot's bounds around everything drawn.
BOUNDS_PADDING = 0.25
BARYCENTER_PASSES = 4
# Distance in rows within which a long edge (one skipping at least one
# rank) counts as cutting through a node it passes; the penalty tapers
# linearly to 0 at this distance. See _reduce_node_crossings.
NODE_CROSSING_RADIUS = 1.0
#: Places along an edge tried for its label, as fractions of its length.
LABEL_FRACTIONS = (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8)


class GraphLayout:
    """Computes renderer-agnostic node, port, edge, cluster and text
    positions for a graph.

    A layered DAG layout drawn left to right: a node's rank (column) is the
    longest path from a source, then a few barycenter passes reorder each
    rank to reduce edge crossings, followed by a pass that moves unrelated
    nodes out of the way of edges skipping ranks. Expanded composites are
    laid out recursively inside a cluster. Cards are as wide as their text;
    an edge takes the direct course unless that passes a card of its level,
    else a detour around them (see
    :mod:`~qewton.visualization.plots.graph.routing`).

    Notes:
        Layout runs in two passes: first every node, port and cluster is placed
        (recursing into expanded composites), then every edge is built from the
        collected port positions, since a composite's boundary ports are only
        positioned once its content has been measured. Both run in screen
        coordinates, rows from the top; the result is mirrored to a plot's
        coordinates, y growing upward.
    """

    @staticmethod
    def compute(
        graph, depth: int = 0, show_port_names: bool = False, show_configs: bool = False
    ) -> GraphLayoutResult:
        """Compute the layout of `graph`.

        Args:
            graph (Graph): The sorted :class:`~qewton.graphs.graphs.Graph` to
                lay out.
            depth: How many levels of composite nodes are expanded into
                clusters.
            show_port_names: Whether the ports of multi-port nodes, and
                those of expanded composites, are named in the cards.
            show_configs: Whether every edge is labeled with the axes of its
                matched data configuration.

        Returns:
            GraphLayoutResult: All nodes, ports, edges, clusters and texts
                in one global frame.

        Raises:
            AssertionError: If the graph has not been sorted.
        """
        assert graph.sorted_nodes, (
            "Graph must be sorted before plotting - call graph.sort() (or "
            "graph.setup()) first."
        )
        context = _Context(graph, show_port_names, show_configs)
        _place_level(context, graph, (), depth, 0.0, 0.0)
        for level in context.levels:
            _build_edges(context, level)
        return _y_upward(
            GraphLayoutResult(
                nodes=context.nodes,
                ports=context.ports,
                edges=context.edges,
                clusters=context.clusters,
                texts=context.texts,
                bounds=_bounds(context),
            )
        )


def _y_upward(result: GraphLayoutResult) -> GraphLayoutResult:
    """The layout mirrored from screen coordinates, in which it is computed
    (y growing downward, rows from the top), to those of a plot (y growing
    upward). Mutates and returns `result`."""

    def box(b):
        return b[0], -b[3], b[2], -b[1]

    ports = {id(p): p for p in result.ports}
    for owner in (*result.nodes, *result.clusters):
        ports.update((id(p), p) for p in (*owner.input_ports, *owner.output_ports))
    for port in ports.values():
        port.y = -port.y
    for node in result.nodes:
        node.y = -node.y
    for cluster in result.clusters:
        cluster.y0, cluster.y1 = -cluster.y1, -cluster.y0
    for edge in result.edges:
        edge.points = [(x, -y) for x, y in edge.points]
        if edge.label_box is not None:
            edge.label_box = box(edge.label_box)
        for frame in edge.label_frames:
            frame.box = box(frame.box)
    for t in (*result.texts, *(t for edge in result.edges for t in edge.label_texts)):
        t.y = -t.y
    x0, x1, y0, y1 = result.bounds
    result.bounds = (x0, x1, -y1, -y0)
    return result


@dataclass
class _Context:
    # What one computation knows and collects.
    graph: object
    show_port_names: bool
    show_configs: bool
    nodes: list = field(default_factory=list)
    ports: list = field(default_factory=list)
    clusters: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    # Port -> (x, y) of its anchor, and -> the box of the card it is on.
    anchor: dict = field(default_factory=dict)
    owner: dict = field(default_factory=dict)
    # Per level: its path of composites, the graph-like and its cards' boxes.
    levels: list = field(default_factory=list)


@dataclass
class _Level:
    path: tuple
    graph_like: object
    cards: list = field(default_factory=list)


#: The category of the nodes of each class, checked in order: Constraint
#: before GraphNode, since some constraints (e.g. MSEConstraint) are
#: GraphNodes too. Any other node is a model.
NODE_CATEGORIES = (
    (Constraint, NodeCategory.CONSTRAINT),
    (DataNode, NodeCategory.DATA),
)


def node_category(node) -> NodeCategory:
    """What a node is, for its colors, read from its class by
    :data:`NODE_CATEGORIES`.

    Args:
        node (Node | type[Node]): A node, or a node class (e.g. to describe
            a type before any node of it exists).

    Returns:
        NodeCategory: The category of the first matching class in
            :data:`NODE_CATEGORIES`; :attr:`NodeCategory.MODEL` otherwise.
    """
    node_class = node if isinstance(node, type) else type(node)
    return next(
        (category for cls, category in NODE_CATEGORIES if issubclass(node_class, cls)),
        NodeCategory.MODEL,
    )


def _expanded(node, remaining_depth) -> bool:
    return isinstance(node, GraphNode) and remaining_depth > 0 and bool(node.inner_graph.sorted_nodes)


def _title_width(name: str) -> float:
    return text.text_width(name, TITLE_SIZE, text.ROMAN, small_caps=True)


def _name_width(name: str) -> float:
    return text.text_width(name, PORT_NAME_SIZE, text.MONO)


def _names_shown(node, context) -> bool:
    return context.show_port_names and len(node.input_ports) + len(node.output_ports) > 1


def _node_size(node, context) -> tuple[float, float]:
    """(width, height) of a leaf node's card: wide enough for its title and
    for the names of the ports in each row if they are shown; high enough
    for a row per port."""
    rows = max(1, len(node.input_ports), len(node.output_ports))
    width = max(CARD_MIN_WIDTH, _title_width(node.name) + 2 * CARD_PADDING)
    if not _names_shown(node, context):
        return width, _port_stack_height(rows) + 2 * PORT_CLEARANCE
    for i in range(rows):
        names = [
            _name_width(ports[i].name)
            for ports in (node.input_ports, node.output_ports)
            if i < len(ports)
        ]
        width = max(width, sum(names) + PORT_NAME_GAP * (len(names) - 1) + 2 * CARD_PADDING)
    return width, TITLE_ROW + PORT_ROW / 2 + _port_stack_height(rows) + PORT_CLEARANCE


def _register_ports(context, ports, x, ys, box, show_labels: bool, is_input: bool) -> list[PortLayout]:
    """Anchors `ports` at x and the given ys, records each anchor and the
    card it is on for edge building, and appends each PortLayout."""
    layouts = []
    for port, y in zip(ports, ys):
        layout = PortLayout(name=port.name, x=x, y=y, is_input=is_input, show_label=show_labels)
        layouts.append(layout)
        context.ports.append(layout)
        context.anchor[port] = (x, y)
        context.owner[port] = box
    return layouts


def _stack(n: int, middle: float) -> list[float]:
    # The heights of n ports stacked a row apart around `middle`.
    return [middle + (i - (n - 1) / 2) * PORT_ROW for i in range(n)]


def _port_stack_height(n: int) -> float:
    # From the first to the last of n stacked ports.
    return max(n - 1, 0) * PORT_ROW


def _rank_nodes(graph_like, level_nodes) -> dict:
    """Rank of each node: longest path from a source, in one pass over the
    topologically sorted level_nodes. Edges from outside this level are
    ignored, so a boundary-fed node is a source within its level."""
    node_set = set(level_nodes)
    rank = {}
    for node in level_nodes:
        preds = [
            edge.from_port.node
            for edge in graph_like.incoming_edges.get(node, [])
            if edge.from_port.node in node_set
        ]
        rank[node] = max((rank[p] for p in preds), default=-1) + 1
    return rank


def _by_rank(graph_like) -> tuple[dict[int, list], dict]:
    level_nodes = graph_like.sorted_nodes
    rank = _rank_nodes(graph_like, level_nodes)
    by_rank: dict[int, list] = {}
    for node in level_nodes:
        by_rank.setdefault(rank[node], []).append(node)
    return by_rank, rank


def _reduce_crossings(graph_like, level_nodes, by_rank: dict[int, list], rank: dict) -> None:
    """Barycenter passes (Sugiyama heuristic): reorder each rank by the mean
    position of its neighbors in the adjacent rank, alternating the sweep
    direction; then _reduce_node_crossings for long edges. Mutates
    by_rank's lists in place."""
    node_set = set(level_nodes)
    position = {node: float(i) for nodes in by_rank.values() for i, node in enumerate(nodes)}

    def neighbors(node, incoming: bool):
        edges = (
            graph_like.incoming_edges.get(node, [])
            if incoming
            else graph_like.outgoing_edges.get(node, [])
        )
        attr = "from_port" if incoming else "to_port"
        return [p for e in edges if (p := getattr(e, attr).node) in node_set]

    def reorder(rank_nodes, incoming: bool):
        if not rank_nodes:
            return
        def barycenter(node):
            ns = neighbors(node, incoming)
            return sum(position[n] for n in ns) / len(ns) if ns else position[node]
        rank_nodes.sort(key=barycenter)
        for i, node in enumerate(rank_nodes):
            position[node] = float(i)

    max_rank = max(by_rank) if by_rank else 0
    for _ in range(BARYCENTER_PASSES):
        for r in range(1, max_rank + 1):
            reorder(by_rank.get(r, []), incoming=True)
        for r in range(max_rank - 1, -1, -1):
            reorder(by_rank.get(r, []), incoming=False)

    # A long edge (rank gap > 1) has no endpoint in the ranks it passes
    # through, so barycenter ordering cannot keep nodes there out of its
    # way; _reduce_node_crossings handles that case.
    def _related(a, b) -> frozenset:
        """`a`, `b` and every node directly adjacent to either. These are
        exempt from the node-crossing penalty of the edge (a, b)."""
        related = {a, b}
        for n in (a, b):
            related.update(p for e in graph_like.outgoing_edges.get(n, []) if (p := e.to_port.node) in node_set)
            related.update(p for e in graph_like.incoming_edges.get(n, []) if (p := e.from_port.node) in node_set)
        return frozenset(related)

    def _candidate_edges():
        # Regular edges. outgoing_edges can point at a node outside this
        # level (a boundary edge to the composite itself), which has no
        # rank, so filter by node_set.
        for node in level_nodes:
            for edge in graph_like.outgoing_edges.get(node, []):
                if edge.to_port.node in node_set:
                    yield node, edge.to_port.node
        # Skip connections do not affect ranks but usually span several,
        # so they are candidates too.
        for edge in graph_like.skip_connections:
            if edge.from_port.node in node_set and edge.to_port.node in node_set:
                yield edge.from_port.node, edge.to_port.node

    long_edges = [
        (src, dst, _related(src, dst))
        for src, dst in _candidate_edges()
        if rank[dst] - rank[src] > 1
    ]
    _reduce_node_crossings(by_rank, rank, position, long_edges)


def _reduce_node_crossings(
    by_rank: dict[int, list], rank: dict, position: dict, long_edges: list[tuple]
) -> None:
    """Reorders each rank so that unrelated nodes avoid the long edges
    passing through it.

    For each intermediate rank `r` of a long edge, the edge's straight line
    gives a virtual row at `r` (linear interpolation of its endpoint rows;
    row indices are comparable across ranks because all ranks of a level
    share one row height). A node within NODE_CROSSING_RADIUS rows of it is
    penalized, unless it is one of the edge's related nodes. Greedy
    adjacent swaps are applied until no swap lowers the penalty. Mutates
    by_rank and position in place."""
    if not long_edges:
        return

    def penalty_at(node, r) -> float:
        row = position[node]
        total = 0.0
        for src, dst, related in long_edges:
            if node in related:
                continue
            sr, dr = rank[src], rank[dst]
            if not (sr < r < dr):
                continue
            t = (r - sr) / (dr - sr)
            virtual_row = position[src] + (position[dst] - position[src]) * t
            gap = abs(row - virtual_row)
            if gap < NODE_CROSSING_RADIUS:
                total += 1.0 - gap / NODE_CROSSING_RADIUS
        return total

    for r, rank_nodes in by_rank.items():
        if len(rank_nodes) < 2:
            continue
        if not any(rank[src] < r < rank[dst] for src, dst, _related in long_edges):
            continue  # no long edge even spans this rank - nothing to dodge
        changed = True
        while changed:
            changed = False
            for i in range(len(rank_nodes) - 1):
                a, b = rank_nodes[i], rank_nodes[i + 1]
                before = penalty_at(a, r) + penalty_at(b, r)
                position[a], position[b] = position[b], position[a]
                after = penalty_at(a, r) + penalty_at(b, r)
                if after < before - 1e-9:
                    rank_nodes[i], rank_nodes[i + 1] = b, a
                    changed = True
                else:
                    position[a], position[b] = position[b], position[a]  # revert


def _column_gaps(context, path, graph_like, by_rank) -> dict[int, float]:
    """Gap after each rank: room for the labels of the edges leaving it,
    if edges are labeled."""
    gaps = {}
    for r, nodes in by_rank.items():
        widest = 0.0
        if context.show_configs:
            for node in nodes:
                for edge in graph_like.outgoing_edges.get(node, []):
                    config = _edge_config(context.graph, path, edge)
                    if config is not None:
                        widest = max(widest, _label_width(config))
        gaps[r] = COLUMN_GAP + widest
    return gaps


def _place_level(context, graph_like, path, remaining_depth, offset_x, offset_y) -> tuple[float, float]:
    """Pass 1 of GraphLayout.compute(): positions every node/port of this
    level, recursing into expanded composites. Records the level with the
    boxes of its cards for pass 2. Returns this level's (width, height)."""
    level = _Level(path, graph_like)
    context.levels.append(level)
    level_nodes = graph_like.sorted_nodes
    if not level_nodes:
        return 0.0, 0.0
    by_rank, rank = _by_rank(graph_like)
    _reduce_crossings(graph_like, level_nodes, by_rank, rank)

    # Column x-offsets are cumulative: a rank containing an expanded
    # composite gets the composite's full measured width.
    rank_widths = {
        r: max(_measure_node_size(context, n, path, remaining_depth)[0] for n in nodes)
        for r, nodes in by_rank.items()
    }
    gaps = _column_gaps(context, path, graph_like, by_rank)
    rank_x, cursor = {}, offset_x
    for r in sorted(by_rank):
        rank_x[r] = cursor + rank_widths[r] / 2
        cursor += rank_widths[r] + gaps[r]
    total_width = cursor - gaps[max(by_rank)] - offset_x

    # One row height for the level, so rows line up across ranks; it also
    # accounts for expanded composites, so nested clusters fit.
    row_height = max(_measure_node_size(context, n, path, remaining_depth)[1] for n in level_nodes) + ROW_GAP

    for r, rank_nodes in by_rank.items():
        for i, node in enumerate(rank_nodes):
            x, y = rank_x[r], offset_y + i * row_height
            if _expanded(node, remaining_depth):
                level.cards.append(_place_cluster(context, node, path, x, y, remaining_depth))
            else:
                level.cards.append(_place_node(context, node, x, y))

    height = max(len(nodes) for nodes in by_rank.values()) * row_height - ROW_GAP
    return total_width, height


def _place_node(context, node, x, y) -> tuple:
    """A leaf node's card centered at (x, y), with its ports and texts;
    returns its box."""
    width, height = _node_size(node, context)
    x0, y0 = x - width / 2, y - height / 2
    box = (x0, y0, x0 + width, y0 + height)
    named = _names_shown(node, context)
    if named:
        rows = [y0 + TITLE_ROW + (i + 0.5) * PORT_ROW for i in range(max(len(node.input_ports), len(node.output_ports)))]
        in_ys, out_ys = rows[: len(node.input_ports)], rows[: len(node.output_ports)]
        title_y = y0 + TITLE_ROW / 2
    else:
        in_ys = _stack(len(node.input_ports), y)
        out_ys = _stack(len(node.output_ports), y)
        title_y = y
    inputs = _register_ports(context, node.input_ports, x0, in_ys, box, named, True)
    outputs = _register_ports(context, node.output_ports, x0 + width, out_ys, box, named, False)
    context.nodes.append(
        NodeLayout(
            label=node.name,
            kind=type(node).__name__,
            category=node_category(node),
            x=x,
            y=y,
            width=width,
            height=height,
            input_ports=inputs,
            output_ports=outputs,
        )
    )
    context.texts.append(
        TextLayout(
            node.name, x0 + CARD_PADDING, _baseline(title_y, TITLE_SIZE), TITLE_SIZE,
            text.ROMAN, small_caps=True, title=True,
        )
    )
    _port_names(context, inputs, x0 + CARD_PADDING, "start")
    _port_names(context, outputs, x0 + width - CARD_PADDING, "end")
    return box


def _port_names(context, ports, x, anchor, rise: float = 0.0) -> None:
    # The names of `ports` at x, `rise` above their middle.
    for port in ports:
        if port.show_label:
            context.texts.append(
                TextLayout(
                    port.name, x, _baseline(port.y - rise, PORT_NAME_SIZE, text.X_HEIGHT),
                    PORT_NAME_SIZE, text.MONO, anchor=anchor,
                )
            )


def _baseline(middle: float, size: float, height: float = text.CAP_HEIGHT) -> float:
    # The baseline that centers letters of the given height at `middle`.
    return middle + height * size / 2


def _cluster_kind(node) -> str:
    # The class name beside a cluster's title, unless the name says it.
    kind = type(node).__name__
    return "" if kind.lower() == node.name.lower() else kind


def _cluster_title_width(node) -> float:
    kind = _cluster_kind(node)
    return _title_width(node.name) + (PORT_NAME_GAP + _name_width(kind) if kind else 0.0)


def _cluster_gaps(context, node, inner_path) -> tuple[float, float]:
    # Room between the cluster's own ports and its content: for their
    # names, and for the labels of the edges from and to them.
    inner = node.inner_graph
    edges_in = list(inner.edges_from_outside)
    edges_out = [
        edge
        for inner_node in inner.sorted_nodes
        for edge in inner.outgoing_edges.get(inner_node, [])
        if edge.to_port.node is node
    ]
    gaps = []
    for ports, edges in ((node.input_ports, edges_in), (node.output_ports, edges_out)):
        if not ports:
            gaps.append(0.0)
            continue
        names = max(_name_width(p.name) for p in ports) + CARD_PADDING if context.show_port_names else 0.0
        labels = 0.0
        if context.show_configs:
            labels = max(
                (
                    _label_width(config)
                    for e in edges
                    if (config := _edge_config(context.graph, inner_path, e)) is not None
                ),
                default=0.0,
            )
        gaps.append(max(CLUSTER_GAP, names + labels + 0.2))
    return gaps[0], gaps[1]


def _measure_node_size(context, node, path, remaining_depth) -> tuple[float, float]:
    """(width, height) a node occupies when placed, without placing
    anything. Must stay in sync with _place_cluster."""
    if not _expanded(node, remaining_depth):
        return _node_size(node, context)
    gap_in, gap_out = _cluster_gaps(context, node, path + (node,))
    inner_width, inner_height = _measure_level(context, node.inner_graph, path + (node,), remaining_depth - 1)
    width = max(
        gap_in + inner_width + gap_out + 2 * CLUSTER_PADDING,
        _cluster_title_width(node) + 2 * CLUSTER_PADDING,
    )
    content = max(
        inner_height, _port_stack_height(len(node.input_ports)), _port_stack_height(len(node.output_ports))
    )
    return width, content + 2 * CLUSTER_PADDING + CLUSTER_TITLE_ROW


def _measure_level(context, graph_like, path, remaining_depth) -> tuple[float, float]:
    if not graph_like.sorted_nodes:
        return 0.0, 0.0
    by_rank, _rank = _by_rank(graph_like)
    gaps = _column_gaps(context, path, graph_like, by_rank)
    sizes = {n: _measure_node_size(context, n, path, remaining_depth) for n in graph_like.sorted_nodes}
    width = sum(max(sizes[n][0] for n in nodes) for nodes in by_rank.values())
    width += sum(gaps[r] for r in sorted(by_rank)[:-1])
    row_height = max(s[1] for s in sizes.values()) + ROW_GAP
    return width, max(len(nodes) for nodes in by_rank.values()) * row_height - ROW_GAP


def _place_cluster(context, node, path, x, y, remaining_depth) -> tuple:
    """Places a composite node's inner graph inside a titled cluster
    centered at (x, y), with the composite's own ports on the cluster
    boundary (inputs left, outputs right); returns its box. Edges are built
    later, in pass 2."""
    inner_path = path + (node,)
    width, height = _measure_node_size(context, node, path, remaining_depth)
    gap_in, gap_out = _cluster_gaps(context, node, inner_path)
    inner_width, inner_height = _measure_level(context, node.inner_graph, inner_path, remaining_depth - 1)
    x0, y0 = x - width / 2, y - height / 2
    box = (x0, y0, x0 + width, y0 + height)
    # The content below the title row, centered in the room left.
    content_top = y0 + CLUSTER_TITLE_ROW + CLUSTER_PADDING
    content_height = height - CLUSTER_TITLE_ROW - 2 * CLUSTER_PADDING
    content_middle = content_top + content_height / 2
    inner_x = x0 + CLUSTER_PADDING + gap_in + (width - 2 * CLUSTER_PADDING - gap_in - gap_out - inner_width) / 2
    first_row = content_middle - inner_height / 2
    # Rows are placed by their centers; the first row's center is half a
    # row below the content's top.
    first_center = first_row + (_measure_row_height(context, node.inner_graph, inner_path, remaining_depth - 1) - ROW_GAP) / 2
    # The cluster comes before those inside it, which are drawn on top.
    index = len(context.clusters)
    _place_level(context, node.inner_graph, inner_path, remaining_depth - 1, inner_x, first_center)

    named = context.show_port_names
    in_ports = _register_ports(
        context, node.input_ports, x0,
        _stack(len(node.input_ports), content_middle),
        box, named, True,
    )
    out_ports = _register_ports(
        context, node.output_ports, x0 + width,
        _stack(len(node.output_ports), content_middle),
        box, named, False,
    )
    context.clusters.insert(
        index,
        ClusterBox(
            label=node.name,
            kind=type(node).__name__,
            category=node_category(node),
            x0=x0,
            y0=y0,
            x1=x0 + width,
            y1=y0 + height,
            input_ports=in_ports,
            output_ports=out_ports,
        )
    )
    title_y = _baseline(y0 + (CLUSTER_TITLE_ROW + CLUSTER_PADDING) / 2, TITLE_SIZE)
    context.texts.append(
        TextLayout(node.name, x0 + CARD_PADDING, title_y, TITLE_SIZE, text.ROMAN, small_caps=True, title=True)
    )
    if kind := _cluster_kind(node):
        context.texts.append(
            TextLayout(
                kind, x0 + CARD_PADDING + _title_width(node.name) + PORT_NAME_GAP,
                title_y, PORT_NAME_SIZE, text.MONO, title=True,
            )
        )
    # Above the edges that continue from the ports inside.
    _port_names(context, in_ports, x0 + CARD_PADDING, "start", rise=CLUSTER_NAME_RISE)
    _port_names(context, out_ports, x0 + width - CARD_PADDING, "end", rise=CLUSTER_NAME_RISE)
    return box


def _measure_row_height(context, graph_like, path, remaining_depth) -> float:
    return max(_measure_node_size(context, n, path, remaining_depth)[1] for n in graph_like.sorted_nodes) + ROW_GAP


def _build_edges(context, level) -> None:
    """Pass 2 of GraphLayout.compute(): builds every edge of a level whose
    two ports have an anchor: outgoing_edges, the edges_from_outside (whose
    source is the outer composite, so they are not in outgoing_edges) and
    skip_connections. Each takes the direct course unless that passes
    another card of the level."""
    graph_like = level.graph_like
    edges = [
        (edge, True)
        for node in graph_like.sorted_nodes
        for edge in graph_like.outgoing_edges.get(node, [])
    ]
    edges += [(edge, True) for edge in graph_like.edges_from_outside]
    edges += [(edge, False) for edge in graph_like.skip_connections]
    placed_labels = []
    for edge, labeled in edges:
        if edge.from_port not in context.anchor or edge.to_port not in context.anchor:
            continue  # an end outside the drawn depth (a collapsed composite's inside)
        start, end = context.anchor[edge.from_port], context.anchor[edge.to_port]
        own = (context.owner[edge.from_port], context.owner[edge.to_port])
        obstacles = [card for card in level.cards if card not in own]
        points = [start, *routing.route(start, end, obstacles), end]
        config = _edge_config(context.graph, level.path, edge) if labeled else None
        edge_layout = EdgeLayout(points=points, label="" if config is None else _label_text(config))
        if config is not None and context.show_configs:
            parts = labels.label_parts(config)
            box = _label_box(labels.label_size(parts, EDGE_LABEL_SIZE), points, level.cards, placed_labels)
            placed_labels.append(box)
            edge_layout.label_box = box
            edge_layout.label_frames, edge_layout.label_texts = labels.place_label(
                parts, box[0], box[1], EDGE_LABEL_SIZE
            )
        context.edges.append(edge_layout)


def _label_width(config) -> float:
    return labels.label_size(labels.label_parts(config), EDGE_LABEL_SIZE)[0]


def _label_box(size, points, cards, placed) -> tuple:
    """The box of an edge's label of `size` (width, height): centered on
    the edge at the first of LABEL_FRACTIONS where it overlaps no card and
    no other label, else at its middle."""
    course = routing.course_through(points)
    width, height = size
    boxes = []
    for fraction in LABEL_FRACTIONS:
        x, y = routing.point_at(course, fraction)
        box = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
        if not any(routing.boxes_overlap(box, other) for other in (*cards, *placed)):
            return box
        boxes.append(box)
    return boxes[0]


def _edge_config(graph, path, edge):
    # The configuration matched by `graph` at the place of the edge's
    # source; a port of the composite itself has the composite's place.
    # Where `graph` matched none, the configuration the composite's own
    # graph declares.
    port = edge.from_port
    within = path[:-1] if path and port.node is path[-1] else path
    config = graph.config_of(port, within=within)
    if config is None and path and port.node is not path[-1]:
        config = path[-1].inner_graph.config_of(port)
    return config


def _label_text(config) -> str:
    # The configuration in words, for the hover text.
    return f"[{', '.join(str(axis) for axis in config.axes)}]"


def _bounds(context) -> tuple[float, float, float, float]:
    """(x0, x1, y0, y1) around every card, edge and label, padded."""
    xs, ys = [], []
    for node in context.nodes:
        xs += [node.x - node.width / 2, node.x + node.width / 2]
        ys += [node.y - node.height / 2, node.y + node.height / 2]
    for cluster in context.clusters:
        xs += [cluster.x0, cluster.x1]
        ys += [cluster.y0, cluster.y1]
    for edge in context.edges:
        for x, y in routing.sample_course(routing.course_through(edge.points), samples=8):
            xs.append(x)
            ys.append(y)
        if edge.label_box is not None:
            xs += [edge.label_box[0], edge.label_box[2]]
            ys += [edge.label_box[1], edge.label_box[3]]
    if not xs:
        return -BOUNDS_PADDING, BOUNDS_PADDING, -BOUNDS_PADDING, BOUNDS_PADDING
    p = BOUNDS_PADDING
    return min(xs) - p, max(xs) + p, min(ys) - p, max(ys) + p
