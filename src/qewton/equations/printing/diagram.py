"""A picture of the coupling graph together with its data, sets and coordinates.

`coupling_diagram(task)` collects what to draw and `plot_coupling` draws it with
matplotlib. Each node (`DiagramNode`) holds what it stands for, an equation's
constraint index, an unknown component, a function, a set or a coordinate; its
label is derived from it. Five columns, left to right:

    equations | unknowns | data | sets | coordinates

- equations: one node per (normalized) constraint, standing for all its components;
- unknowns: the unknown components of the coupling graph;
- data: the fixed and varying functions occurring in the equations;
- sets: where the equations are posed and the functions are evaluated;
- coordinates: the coordinates the sets live in.

Edge kinds, each stored as (left node, right node) in column order:

- `contains`: equation → unknown component (`matched` if the matching pairs them);
- `occurs`: equation → data function;
- `posed`: equation → set it holds on;
- `on`: unknown component or data function → set it is evaluated on;
- `in`: set → coordinate.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from qewton.equations.analysis import AnalysisContext, evaluation_sets
from qewton.equations.model import Constraint, Role, Task


class Column(str, Enum):
    """The columns of the diagram, left to right."""

    EQUATIONS = "equations"
    UNKNOWNS = "unknowns"
    DATA = "data"
    SETS = "sets"
    COORDINATES = "coordinates"

    def __str__(self) -> str:
        return self.value

    def label(self, item: Any) -> str:
        """The text of the node of `item` in this column."""
        return _LABELS[self](item)


# How each column writes its items: an equation by its constraint number (c1 for the
# first), an unknown component and a set as they print, a data function and a
# coordinate by name.
_LABELS: dict[Column, Callable[[Any], str]] = {
    Column.EQUATIONS: lambda index: f"c{index + 1}",
    Column.UNKNOWNS: str,
    Column.DATA: lambda symbol: symbol.name,
    Column.SETS: str,
    Column.COORDINATES: lambda coordinate: str(coordinate.name),
}


class EdgeKind(str, Enum):
    """The kinds of edges (see the module docstring)."""

    CONTAINS = "contains"
    OCCURS = "occurs"
    POSED = "posed"
    ON = "on"
    IN = "in"

    def __str__(self) -> str:
        return self.value


COLUMNS = tuple(Column)


@dataclass(frozen=True)
class DiagramNode:
    """A node of the diagram: `item` in `column`. The item is the constraint index
    of an equation, an `UnknownNode`, a data `FunctionSymbol`, a `SetNode` or a
    coordinate `Variable`."""

    column: Column
    item: Hashable

    @property
    def label(self) -> str:
        """The text drawn for the node, e.g. "c1" or "u[0]"."""
        return self.column.label(self.item)


@dataclass(frozen=True)
class Edge:
    """A link of kind `kind` from `left` to `right`, with `left` in an earlier column
    than `right`."""

    kind: EdgeKind
    left: DiagramNode
    right: DiagramNode
    matched: bool = False


@dataclass(frozen=True)
class CouplingDiagram:
    """The nodes of each column in drawing order, the edges, and the role of each
    unknown component and data function."""

    columns: dict[Column, tuple[DiagramNode, ...]]
    edges: tuple[Edge, ...]
    roles: dict[DiagramNode, Role]

    def labels(self, column: Column) -> tuple[str, ...]:
        """The labels of the nodes of `column`, in drawing order."""
        return tuple(node.label for node in self.columns[column])

    @classmethod
    def of(cls, ctx: AnalysisContext) -> CouplingDiagram:
        """The diagram of an analysed task."""
        return CouplingDiagramBuilder(ctx).build()


@dataclass
class CouplingDiagramBuilder:
    """Collects the nodes and edges of the coupling diagram of one analysed task."""

    ctx: AnalysisContext
    columns: dict[Column, list[DiagramNode]] = field(
        default_factory=lambda: {column: [] for column in Column}
    )
    edges: list[Edge] = field(default_factory=list)
    roles: dict[DiagramNode, Role] = field(default_factory=dict)

    def build(self) -> CouplingDiagram:
        """The diagram: equations with their data and sets, the unknown components
        with the coupling edges, the evaluation sets, and the coordinates of every
        set."""
        graph = self.ctx.coupling
        for unknown in graph.unknowns:
            node = DiagramNode(Column.UNKNOWNS, unknown)
            self.columns[Column.UNKNOWNS].append(node)
            self.roles[node] = Role.UNKNOWN
        for index, constraint in enumerate(self.ctx.problem.constraints):
            self._add_constraint(index, constraint)
        for equation, unknown in graph.edges:
            self.add(
                EdgeKind.CONTAINS,
                DiagramNode(Column.EQUATIONS, equation.constraint_index),
                DiagramNode(Column.UNKNOWNS, unknown),
                (equation, unknown) in graph.matching,
            )
        self._add_evaluations()
        for node in list(self.columns[Column.SETS]):
            for coordinate in node.item.ordered_coordinates:  # type: ignore[attr-defined]
                self.add(EdgeKind.IN, node, DiagramNode(Column.COORDINATES, coordinate))
        return CouplingDiagram(
            {column: tuple(nodes) for column, nodes in self.columns.items()},
            tuple(self.edges),
            self.roles,
        )

    def add(
        self, kind: EdgeKind, left: DiagramNode, right: DiagramNode, matched: bool = False
    ) -> None:
        """Add an edge, and its nodes if they are new."""
        for node in (left, right):
            if node not in self.columns[node.column]:
                self.columns[node.column].append(node)
        edge = Edge(kind, left, right, matched)
        if edge not in self.edges:
            self.edges.append(edge)

    def _add_constraint(self, index: int, constraint: Constraint) -> None:
        """The equation node of the constraint with index `index`, with an edge to
        each data function in it and to each set it is posed on."""
        task = self.ctx.task
        equation = DiagramNode(Column.EQUATIONS, index)
        self.columns[Column.EQUATIONS].append(equation)
        for symbol in sorted(constraint.symbols(), key=lambda s: s.name):
            role = task.roles[symbol]
            if role is not Role.UNKNOWN:
                node = DiagramNode(Column.DATA, symbol)
                self.roles[node] = role
                self.add(EdgeKind.OCCURS, equation, node)
        for where in constraint.sets():
            self.add(EdgeKind.POSED, equation, DiagramNode(Column.SETS, where))

    def _add_evaluations(self) -> None:
        """An `on` edge from every unknown component and every drawn data function to
        each set it is evaluated on."""
        task = self.ctx.task
        for symbol, sets in evaluation_sets(self.ctx.problem).items():
            if task.roles[symbol] is Role.UNKNOWN:
                nodes = [
                    DiagramNode(Column.UNKNOWNS, u)
                    for u in self.ctx.coupling.unknowns
                    if u.symbol == symbol
                ]
            elif DiagramNode(Column.DATA, symbol) in self.columns[Column.DATA]:
                nodes = [DiagramNode(Column.DATA, symbol)]
            else:
                continue
            for where in sorted(sets, key=str):
                for node in nodes:
                    self.add(EdgeKind.ON, node, DiagramNode(Column.SETS, where))


def coupling_diagram(task: Task | AnalysisContext) -> CouplingDiagram:
    """The nodes and edges of the extended coupling graph of a task."""
    return CouplingDiagram.of(AnalysisContext.of(task))


class CouplingPlot:
    """Draws a `CouplingDiagram` with matplotlib: one column of boxes per kind of
    node, coloured by column or role, and the edges styled by kind."""

    column_colors = {
        Column.EQUATIONS: "tab:orange",
        Column.UNKNOWNS: "tab:green",
        Column.DATA: "tab:purple",
        Column.SETS: "tab:red",
        Column.COORDINATES: "tab:gray",
    }
    role_colors = {
        Role.UNKNOWN: "tab:green",
        Role.FIXED: "tab:purple",
        Role.VARYING: "tab:pink",
    }
    # kind: (colour, line style, width, legend label)
    edge_styles = {
        EdgeKind.CONTAINS: ("0.75", "-", 1.0, "contains unknown"),
        EdgeKind.OCCURS: ("0.55", "--", 1.0, "contains data"),
        EdgeKind.POSED: ("tab:red", ":", 1.3, "equation posed on"),
        EdgeKind.ON: ("tab:green", "-", 0.8, "evaluated on"),
        EdgeKind.IN: ("tab:red", "-", 0.8, "set lives in"),
    }
    matched = ("tab:blue", 2.8)

    def __init__(self, diagram: CouplingDiagram) -> None:
        self.diagram = diagram
        self.position: dict[DiagramNode, tuple[float, float]] = {}
        for x, column in enumerate(COLUMNS):
            nodes = diagram.columns[column]
            for i, node in enumerate(nodes):
                self.position[node] = (x, 1 - (i + 0.5) / len(nodes))

    def draw(self, ax: Any = None) -> Any:
        """Draw onto the matplotlib Axes `ax`, or a new figure's; return the Axes."""
        import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

        if ax is None:
            _, ax = plt.subplots(figsize=(12, 5))
        self._edges(ax)
        self._nodes(ax)
        for x, name in enumerate(COLUMNS):
            ax.text(x, 1.06, name, ha="center", weight="bold")
        self._legend(ax)
        ax.set_xlim(-0.5, len(COLUMNS) - 0.5)
        ax.set_ylim(-0.05, 1.12)
        ax.axis("off")
        return ax

    def _edges(self, ax: Any) -> None:
        for edge in self.diagram.edges:
            (x0, y0), (x1, y1) = self.position[edge.left], self.position[edge.right]
            color, style, width, _ = self.edge_styles[edge.kind]
            if edge.matched:
                color, width = self.matched
            ax.plot([x0, x1], [y0, y1], color=color, ls=style, lw=width, zorder=1)

    def _nodes(self, ax: Any) -> None:
        for node, (x, y) in self.position.items():
            role = self.diagram.roles.get(node)
            label = node.label
            ax.text(
                x,
                y,
                f"{label}\n[{role.value}]" if role else label,
                ha="center",
                va="center",
                fontsize=8,
                color="white",
                weight="bold",
                zorder=3,
                bbox={
                    "boxstyle": "round,pad=0.4",
                    "fc": self.role_colors.get(role, self.column_colors[node.column]),
                    "ec": "none",
                },
            )

    def _legend(self, ax: Any) -> None:
        from matplotlib.lines import Line2D  # pylint: disable=import-outside-toplevel

        color, width = self.matched
        handles = [Line2D([0], [0], color=color, lw=width, label="matching")]
        handles += [
            Line2D([0], [0], color=color, ls=style, lw=width, label=label)
            for color, style, width, label in self.edge_styles.values()
        ]
        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.1),
            ncol=3,
            frameon=False,
        )


def plot_coupling(task: Task | AnalysisContext, ax: Any = None) -> Any:
    """Draw the coupling diagram of a task onto the matplotlib Axes `ax` (a new
    figure if None) and return the Axes."""
    return CouplingPlot(coupling_diagram(task)).draw(ax)
