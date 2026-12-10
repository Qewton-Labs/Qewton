"""Plot of computation graphs: :class:`GraphPlot`."""

from qewton.visualization.plots.base import Plot
from qewton.visualization.plots.graph.layout import PIXELS_PER_UNIT, GraphLayout, node_category
from qewton.visualization.plots.graph.result import GraphLayoutResult


class GraphPlot(Plot):
    """A computation graph as a node-link diagram, drawn left to right in a
    2D cell whose axes it hides, at a natural size: its cards and their
    text are as large at any graph size.

    Args:
        graph (Graph): The graph to draw; must already be sorted
            (``graph.sort()`` or ``graph.setup()``).
        depth: How many levels of composite nodes
            (:class:`~qewton.graphs.control_nodes.graph_node.GraphNode`
            subclasses) are expanded inline as a labeled cluster instead of
            drawn as a single box. 0 collapses every composite.
        show_port_names: Whether the ports of multi-port nodes, and those
            of expanded composites, are named in their cards.
        show_configs: Whether every edge is labeled with the axes of its
            matched data configuration; otherwise they are shown on hover.
        title: Heading of the plot's cell.

    Attributes:
        graph (Graph): The drawn graph.
        depth (int): Number of expanded composite levels.
        show_port_names (bool): Whether port names are drawn.
        show_configs (bool): Whether every edge is labeled.
    """

    dim = 2

    def __init__(
        self,
        graph,
        depth: int = 0,
        show_port_names: bool = False,
        show_configs: bool = False,
        title: str | None = None,
    ) -> None:
        super().__init__(title=title)
        self.graph = graph
        self.depth = depth
        self.show_port_names = show_port_names
        self.show_configs = show_configs

    margin = 0.0
    pixels_per_unit = PIXELS_PER_UNIT

    @property
    def scaled_channels(self) -> tuple[str, ...]:
        return ("x", "y")

    def train_scales(self, axes) -> None:
        """Train x and y over the bounds of the layout, so the cell takes
        the graph's aspect.

        See :meth:`~qewton.visualization.plots.base.Plot.train_scales`.
        """
        x0, x1, y0, y1 = self._layout().bounds
        axes["x"].train([x0, x1])
        axes["y"].train([y0, y1])

    def evaluate(self) -> list[GraphLayoutResult]:
        """The layout of the graph.

        Returns:
            list of GraphLayoutResult: One Result with the positioned
                nodes, ports, edges, clusters and texts.

        See Also:
            :meth:`~qewton.visualization.plots.graph.layout.GraphLayout.compute`
        """
        return [self._layout()]

    def _layout(self) -> GraphLayoutResult:
        return GraphLayout.compute(
            self.graph,
            depth=self.depth,
            show_port_names=self.show_port_names,
            show_configs=self.show_configs,
        )
