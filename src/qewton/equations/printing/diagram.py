"""A picture of the coupling graph together with its data, sets and coordinates.

`coupling_diagram(task)` collects what to draw as plain data and `plot_coupling`
draws it with matplotlib. Five columns, left to right:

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

from dataclasses import dataclass, field
from typing import Any

from qewton.equations.analysis.context import AnalysisContext
from qewton.equations.analysis.prepare.signatures import evaluation_sets
from qewton.equations.geometry.sets import Domain, SetNode, Slice
from qewton.equations.model.task import Role, Task

COLUMNS = ("equations", "unknowns", "data", "sets", "coordinates")

# A node is (column, label), e.g. ("unknowns", "u[0]").
Node = tuple[str, str]


@dataclass(frozen=True)
class Edge:
    """A link of kind `kind` (see the module docstring) from `left` to `right`, with
    `left` in an earlier column than `right`."""

    kind: str
    left: Node
    right: Node
    matched: bool = False


@dataclass(frozen=True)
class CouplingDiagram:
    """The nodes of each column in drawing order, the edges, and the role of each
    unknown component and data function."""

    columns: dict[str, tuple[str, ...]]
    edges: tuple[Edge, ...]
    roles: dict[Node, Role]


@dataclass
class _DiagramBuilder:
    """Collects the nodes and edges of the diagram of one analysed task."""

    ctx: AnalysisContext
    columns: dict[str, list[str]] = field(
        default_factory=lambda: {name: [] for name in COLUMNS}
    )
    edges: list[Edge] = field(default_factory=list)
    roles: dict[Node, Role] = field(default_factory=dict)
    sets: dict[str, SetNode] = field(default_factory=dict)

    def build(self) -> CouplingDiagram:
        graph = self.ctx.coupling
        self.columns["unknowns"] = [str(unknown) for unknown in graph.unknowns]
        for unknown in graph.unknowns:
            self.roles[("unknowns", str(unknown))] = Role.UNKNOWN
        for index, constraint in enumerate(self.ctx.problem.constraints):
            self._add_constraint(f"c{index + 1}", constraint)
        for equation, unknown in graph.edges:
            self.add(
                "contains",
                ("equations", f"c{equation.constraint + 1}"),
                ("unknowns", str(unknown)),
                (equation, unknown) in graph.matching,
            )
        self._add_evaluations()
        for label in list(self.columns["sets"]):
            for axis in _coordinates_of(self.sets[label]):
                self.add("in", ("sets", label), ("coordinates", axis))
        return CouplingDiagram(
            {name: tuple(nodes) for name, nodes in self.columns.items()},
            tuple(self.edges),
            self.roles,
        )

    def add(self, kind: str, left: Node, right: Node, matched: bool = False) -> None:
        """Add an edge, and its nodes if they are new."""
        for column, label in (left, right):
            if label not in self.columns[column]:
                self.columns[column].append(label)
        edge = Edge(kind, left, right, matched)
        if edge not in self.edges:
            self.edges.append(edge)

    def _add_constraint(self, label: str, constraint) -> None:
        task = self.ctx.task
        self.columns["equations"].append(label)
        for symbol in sorted(constraint.symbols(), key=lambda s: s.name):
            role = task.roles[symbol]
            if role is not Role.UNKNOWN:
                node = ("data", symbol.name)
                self.roles[node] = role
                self.add("occurs", ("equations", label), node)
        for where in constraint.sets():
            self.sets[str(where)] = where
            self.add("posed", ("equations", label), ("sets", str(where)))

    def _add_evaluations(self) -> None:
        """An `on` edge from every unknown component and every drawn data function to
        each set it is evaluated on."""
        task = self.ctx.task
        for symbol, sets in evaluation_sets(self.ctx.problem).items():
            if task.roles[symbol] is Role.UNKNOWN:
                nodes = [
                    ("unknowns", str(u))
                    for u in self.ctx.coupling.unknowns
                    if u.symbol == symbol
                ]
            elif symbol.name in self.columns["data"]:
                nodes = [("data", symbol.name)]
            else:
                continue
            for where in sorted(sets, key=str):
                self.sets[str(where)] = where
                for node in nodes:
                    self.add("on", node, ("sets", str(where)))


def _coordinates_of(where: SetNode) -> list[str]:
    """The names of the coordinates a set lives in, in the order of its factors."""
    if isinstance(where, Slice):
        found = [where.axis.whole.name]
    elif isinstance(where, Domain):
        found = [where.ambient.name]
    else:
        found = [name for part in where.built_from() for name in _coordinates_of(part)]
    return list(dict.fromkeys(str(name) for name in found))


def coupling_diagram(task: Task | AnalysisContext) -> CouplingDiagram:
    """The nodes and edges of the extended coupling graph of a task."""
    return _DiagramBuilder(AnalysisContext.of(task)).build()


class CouplingPlot:
    """Draws a `CouplingDiagram` with matplotlib: one column of boxes per kind of
    node, coloured by column or role, and the edges styled by kind."""

    column_colors = {
        "equations": "tab:orange",
        "unknowns": "tab:green",
        "data": "tab:purple",
        "sets": "tab:red",
        "coordinates": "tab:gray",
    }
    role_colors = {
        Role.UNKNOWN: "tab:green",
        Role.FIXED: "tab:purple",
        Role.VARYING: "tab:pink",
    }
    # kind: (colour, line style, width, legend label)
    edge_styles = {
        "contains": ("0.75", "-", 1.0, "contains unknown"),
        "occurs": ("0.55", "--", 1.0, "contains data"),
        "posed": ("tab:red", ":", 1.3, "equation posed on"),
        "on": ("tab:green", "-", 0.8, "evaluated on"),
        "in": ("tab:red", "-", 0.8, "set lives in"),
    }
    matched = ("tab:blue", 2.8)

    def __init__(self, diagram: CouplingDiagram) -> None:
        self.diagram = diagram
        self.position: dict[Node, tuple[float, float]] = {}
        for x, name in enumerate(COLUMNS):
            labels = diagram.columns[name]
            for i, label in enumerate(labels):
                self.position[(name, label)] = (x, 1 - (i + 0.5) / len(labels))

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
        for (name, label), (x, y) in self.position.items():
            role = self.diagram.roles.get((name, label))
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
                    "fc": self.role_colors.get(role, self.column_colors[name]),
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
