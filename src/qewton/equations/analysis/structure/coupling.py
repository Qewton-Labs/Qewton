"""Structural equation/unknown coupling, matching and block ordering."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod

from qewton.equations.model import constraint_shape, Constraint, Problem
from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import Shape


@dataclass(frozen=True)
class EquationNode:
    """One scalar component of a constraint, indexed from zero."""

    constraint_index: int
    component: int

    def __str__(self) -> str:
        return f"c{self.constraint_index + 1}[{self.component}]"


@dataclass(frozen=True)
class UnknownNode:
    """One scalar component of an unknown function, indexed from zero."""

    symbol: FunctionSymbol
    component: int

    def __str__(self) -> str:
        return f"{self.symbol.variable.name}[{self.component}]"


@dataclass(frozen=True)
class CouplingBlock:
    """A strongly connected block after pairing matched equations and unknowns."""

    equations: tuple[EquationNode, ...]
    unknowns: tuple[UnknownNode, ...]

    @property
    def constraint_indices(self) -> tuple[int, ...]:
        """The indices of the constraints whose components are in the block."""
        return tuple(sorted({e.constraint_index for e in self.equations}))

    @property
    def symbols(self) -> tuple[FunctionSymbol, ...]:
        """The unknown functions of the block, in order of first component."""
        return tuple(dict.fromkeys(node.symbol for node in self.unknowns))


@dataclass(frozen=True)
class CouplingGraph:
    """Scalar equation/unknown incidence graph and structural analysis.

    Edges mean that an equation structurally contains an unknown. Edges are per
    symbol: an equation is connected to every component of each unknown in it, even
    when only some components (`u[i]`) occur.
    """

    equations: tuple[EquationNode, ...]
    unknowns: tuple[UnknownNode, ...]
    edges: tuple[tuple[EquationNode, UnknownNode], ...]
    matching: tuple[tuple[EquationNode, UnknownNode], ...]
    blocks: tuple[CouplingBlock, ...]
    unmatched_equations: tuple[EquationNode, ...]
    unmatched_unknowns: tuple[UnknownNode, ...]

    @property
    def has_full_matching(self) -> bool:
        """Whether every equation and unknown component can be paired."""
        return len(self.matching) == len(self.equations) == len(self.unknowns)


def _symbols(
    constraint: Constraint, unknowns: frozenset[FunctionSymbol]
) -> set[FunctionSymbol]:
    return {s for s in constraint.symbols() if s in unknowns}


def _strong_components(
    nodes: tuple[UnknownNode, ...],
    adjacency: dict[UnknownNode, set[UnknownNode]],
    equation_for: dict[UnknownNode, EquationNode],
) -> tuple[CouplingBlock, ...]:
    """Tarjan SCCs on the graph of unknowns induced by matched equation rows."""
    components = _tarjan_components(nodes, adjacency)
    ordered = _topological_components(components, adjacency, nodes)
    order = {node: position for position, node in enumerate(nodes)}
    return tuple(
        CouplingBlock(
            tuple(
                sorted(
                    (equation_for[node] for node in group),
                    key=lambda equation: (
                        equation.constraint_index,
                        equation.component,
                    ),
                )
            ),
            tuple(sorted(group, key=order.__getitem__)),
        )
        for group in ordered
    )


def _tarjan_components(
    nodes: tuple[UnknownNode, ...],
    adjacency: dict[UnknownNode, set[UnknownNode]],
) -> list[tuple[UnknownNode, ...]]:
    # Tarjan's traversal needs separate index, low-link, stack, active and result state.
    # pylint: disable=too-many-locals
    index = 0
    indices: dict[UnknownNode, int] = {}
    low: dict[UnknownNode, int] = {}
    stack: list[UnknownNode] = []
    active: set[UnknownNode] = set()
    components: list[tuple[UnknownNode, ...]] = []

    def visit(node: UnknownNode) -> None:
        nonlocal index
        indices[node] = low[node] = index
        index += 1
        stack.append(node)
        active.add(node)
        for neighbor in adjacency[node]:
            if neighbor not in indices:
                visit(neighbor)
                low[node] = min(low[node], low[neighbor])
            elif neighbor in active:
                low[node] = min(low[node], indices[neighbor])
        if low[node] == indices[node]:
            component = []
            while True:
                member = stack.pop()
                active.remove(member)
                component.append(member)
                if member == node:
                    break
            components.append(tuple(component))

    for node in nodes:
        if node not in indices:
            visit(node)
    return components


def _topological_components(
    components: list[tuple[UnknownNode, ...]],
    adjacency: dict[UnknownNode, set[UnknownNode]],
    nodes: tuple[UnknownNode, ...],
) -> list[tuple[UnknownNode, ...]]:
    order = {node: position for position, node in enumerate(nodes)}
    component_edges, indegree = _condensation(components, adjacency)
    ready = sorted(
        (i for i, count in indegree.items() if count == 0),
        key=lambda i: min(order[node] for node in components[i]),
    )
    ordered_components = []
    while ready:
        component_index = ready.pop(0)
        ordered_components.append(components[component_index])
        for neighbor in sorted(
            component_edges[component_index],
            key=lambda i: min(order[node] for node in components[i]),
        ):
            indegree[neighbor] -= 1
            if indegree[neighbor] == 0:
                ready.append(neighbor)
                ready.sort(key=lambda i: min(order[node] for node in components[i]))
    return ordered_components


def _condensation(
    components: list[tuple[UnknownNode, ...]],
    adjacency: dict[UnknownNode, set[UnknownNode]],
) -> tuple[dict[int, set[int]], dict[int, int]]:
    component_of = {
        node: group_index
        for group_index, group in enumerate(components)
        for node in group
    }
    component_edges = {i: set() for i in range(len(components))}
    indegree = {i: 0 for i in range(len(components))}
    for source, targets in adjacency.items():
        for target in targets:
            left, right = component_of[source], component_of[target]
            if left != right and right not in component_edges[left]:
                component_edges[left].add(right)
                indegree[right] += 1
    return component_edges, indegree


def _nodes(
    constraints: tuple[Constraint, ...],
    unknowns: Sequence[FunctionSymbol],
    shapes: Mapping[FunctionSymbol, Shape],
) -> tuple[tuple[EquationNode, ...], tuple[UnknownNode, ...]]:
    equations = tuple(
        EquationNode(index, component)
        for index, constraint in enumerate(constraints)
        for component in range(prod(constraint_shape(constraint, shapes)))
    )
    unknown_nodes = tuple(
        UnknownNode(symbol, component)
        for symbol in unknowns
        for component in range(prod(shapes[symbol]))
    )
    return equations, unknown_nodes


def _incidence(
    constraints: tuple[Constraint, ...],
    equations: tuple[EquationNode, ...],
    unknowns: tuple[UnknownNode, ...],
    unknown_set: frozenset[FunctionSymbol],
) -> tuple[
    dict[EquationNode, tuple[UnknownNode, ...]],
    tuple[tuple[EquationNode, UnknownNode], ...],
]:
    incidence: dict[EquationNode, tuple[UnknownNode, ...]] = {}
    edges = []
    for constraint_index, constraint in enumerate(constraints):
        symbols = _symbols(constraint, unknown_set)
        components = tuple(node for node in unknowns if node.symbol in symbols)
        for equation in (
            node for node in equations if node.constraint_index == constraint_index
        ):
            incidence[equation] = components
            edges.extend((equation, node) for node in components)
    return incidence, tuple(edges)


def _interface_links(
    constraints: tuple[Constraint, ...],
    unknowns: tuple[UnknownNode, ...],
    unknown_set: frozenset[FunctionSymbol],
) -> list[tuple[UnknownNode, ...]]:
    """The unknown components related by each condition on an interface."""
    links = []
    for constraint in constraints:
        if constraint.on is None or constraint.on.containing_interface is None:
            continue
        symbols = _symbols(constraint, unknown_set)
        if len(symbols) > 1:
            links.append(tuple(node for node in unknowns if node.symbol in symbols))
    return links


def _maximum_matching(
    equations: tuple[EquationNode, ...],
    incidence: dict[EquationNode, tuple[UnknownNode, ...]],
) -> tuple[tuple[tuple[EquationNode, UnknownNode], ...], set[UnknownNode]]:
    matched: dict[UnknownNode, EquationNode] = {}

    def augment(equation: EquationNode, seen: set[UnknownNode]) -> bool:
        for unknown in incidence[equation]:
            if unknown in seen:
                continue
            seen.add(unknown)
            previous = matched.get(unknown)
            if previous is None or augment(previous, seen):
                matched[unknown] = equation
                return True
        return False

    for equation in equations:
        augment(equation, set())
    return (
        tuple(
            (equation, unknown)
            for unknown, equation in sorted(
                matched.items(),
                key=lambda item: (item[1].constraint_index, item[1].component),
            )
        ),
        set(matched),
    )


def _matched_adjacency(
    matching: tuple[tuple[EquationNode, UnknownNode], ...],
    incidence: dict[EquationNode, tuple[UnknownNode, ...]],
    matched_unknowns: set[UnknownNode],
) -> dict[UnknownNode, set[UnknownNode]]:
    adjacency = {unknown: set() for unknown in matched_unknowns}
    for equation, paired in matching:
        for unknown in incidence[equation]:
            if unknown in matched_unknowns:
                adjacency[unknown].add(paired)
    return adjacency


def _blocks(
    unknowns: tuple[UnknownNode, ...],
    matching: tuple[tuple[EquationNode, UnknownNode], ...],
    incidence: dict[EquationNode, tuple[UnknownNode, ...]],
    matched_unknowns: set[UnknownNode],
    links: list[tuple[UnknownNode, ...]],
) -> tuple[CouplingBlock, ...]:
    equation_for = {unknown: equation for equation, unknown in matching}
    adjacency = _matched_adjacency(matching, incidence, matched_unknowns)
    # An interface condition couples the unknowns it relates both ways.
    for linked in links:
        members = [node for node in linked if node in matched_unknowns]
        for node in members:
            adjacency[node].update(m for m in members if m != node)
    ordered = tuple(node for node in unknowns if node in matched_unknowns)
    return _strong_components(ordered, adjacency, equation_for)


def build_coupling_graph(
    problem: Problem,
    unknowns: Sequence[FunctionSymbol],
    shapes: Mapping[FunctionSymbol, Shape],
) -> CouplingGraph:
    """Build the scalar bipartite graph, a maximum matching and matched SCC blocks.

    `problem` is the normalized problem, `unknowns` are in the order their components
    are numbered, and `shapes` holds the output shape of every function.

    Matching uses a deterministic augmenting-path algorithm. For the block ordering,
    each matched equation is paired with its matched unknown; an incidence to another
    matched unknown becomes a directed edge between the two unknowns. Unmatched rows
    and columns are reported separately and are excluded from blocks. A condition on
    an interface couples the unknowns it relates in both directions, so the unknowns
    of two subdomains joined by interface conditions form one block.
    """
    equation_nodes, unknown_nodes = _nodes(problem.constraints, unknowns, shapes)
    incidence, edges = _incidence(
        problem.constraints, equation_nodes, unknown_nodes, frozenset(unknowns)
    )
    matching, matched_unknowns = _maximum_matching(equation_nodes, incidence)
    matched_equations = {equation for equation, _ in matching}
    unmatched_equations = tuple(
        node for node in equation_nodes if node not in matched_equations
    )
    unmatched_unknowns = tuple(
        node for node in unknown_nodes if node not in matched_unknowns
    )
    return CouplingGraph(
        equation_nodes,
        unknown_nodes,
        edges,
        matching,
        _blocks(
            unknown_nodes,
            matching,
            incidence,
            matched_unknowns,
            _interface_links(problem.constraints, unknown_nodes, frozenset(unknowns)),
        ),
        unmatched_equations,
        unmatched_unknowns,
    )
