"""Batch-axis propagation from varying data and geometry to unknowns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from qewton.config.variables import Variable
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.geometry.sets import SetNode, depends_on
from qewton.equations.model.constraints import Constraint
from qewton.equations.model.problem import Problem

if TYPE_CHECKING:
    from qewton.equations.model.task import LearnedMapping

BatchAxes = Mapping[FunctionSymbol | SetNode, Variable]


def _constraint_axes(
    problem: Problem,
    constraint: Constraint,
    varying: tuple[dict[FunctionSymbol, Variable], dict[SetNode, Variable]],
) -> set[Variable]:
    """The axes of the varying functions in `constraint` and of the varying sets its
    evaluation sets derive from."""
    functions, sets = varying
    axes = {functions[s] for s in constraint.symbols() if s in functions}
    for evaluated_on in constraint.sets():
        for varying_set, axis in sets.items():
            if depends_on(evaluated_on, varying_set, problem.partitions):
                axes.add(axis)
    return axes


def _reached(
    starts: set[FunctionSymbol],
    edges: dict[FunctionSymbol, set[FunctionSymbol]],
) -> set[FunctionSymbol]:
    visited = set(starts)
    pending = list(starts)
    while pending:
        symbol = pending.pop()
        for neighbor in edges[symbol] - visited:
            visited.add(neighbor)
            pending.append(neighbor)
    return visited


def _varying(
    batch_axes: BatchAxes,
) -> tuple[dict[FunctionSymbol, Variable], dict[SetNode, Variable]]:
    """The varying functions and the varying sets, each with its axis."""
    functions = {s: a for s, a in batch_axes.items() if isinstance(s, FunctionSymbol)}
    sets = {s: a for s, a in batch_axes.items() if isinstance(s, SetNode)}
    return functions, sets  # type: ignore[return-value]


def _influence(
    problem: Problem,
    unknowns: frozenset[FunctionSymbol],
    batch_axes: BatchAxes,
    owners: Mapping[int, FunctionSymbol],
) -> tuple[
    dict[FunctionSymbol, set[FunctionSymbol]], dict[Variable, set[FunctionSymbol]]
]:
    """The dependence edges between unknowns (from s to every unknown whose
    constraint uses s), and the unknowns each axis starts at."""
    varying = _varying(batch_axes)
    edges: dict[FunctionSymbol, set[FunctionSymbol]] = {s: set() for s in unknowns}
    seeds: dict[Variable, set[FunctionSymbol]] = {}
    for index, constraint in enumerate(problem.constraints):
        involved = set(constraint.symbols()) & unknowns
        owner = owners.get(index)
        # The owner is reached even if it does not occur, as the pressure of
        # div u = 0.
        targets = {owner} if owner in unknowns else involved
        for symbol in involved:
            edges[symbol].update(targets - {symbol})
        for axis in _constraint_axes(problem, constraint, varying):
            seeds.setdefault(axis, set()).update(targets)
    return edges, seeds


def build_inherited_batch_axes(
    problem: Problem,
    unknowns: Sequence[FunctionSymbol],
    batch_axes: BatchAxes,
    owners: Mapping[int, FunctionSymbol] | None = None,
    mapping: LearnedMapping | None = None,
) -> dict[FunctionSymbol, tuple[Variable, ...]]:
    """Axes inherited by unknowns that depend on varying functions or sets.

    `problem` is the normalized problem, `batch_axes` the parameter axis of each
    varying function or set (`Task.batch_axes`), and `owners` the unknown each
    constraint determines, by index: the partner of a bulk equation, the principal
    unknown of a condition (see `AnalysisContext`). `mapping`, the learned mapping
    of a learning task (`Task.mapping`), makes its outputs depend on its inputs, so
    the axes of the inputs seed the outputs.

    A varying function seeds the owner of each constraint it occurs in. A varying set
    seeds the owners of the constraints whose evaluation set is derived from it,
    including sibling parts of a declared partition. An axis then passes from an
    unknown to the owners of the constraints that use it: a varying conductivity in a
    heat equation reaches the temperature, and the flow only if the temperature enters
    the flow equations. A constraint without an owner passes its axes to all its
    unknowns, and so does every constraint when `owners` is not given.

    Returns only inherited axes; a varying function keeps its own axis in
    ``task.batch_axes``. Axes are ordered by name for reproducible reports.
    """
    if not unknowns:
        return {}
    unknown_set = frozenset(unknowns)
    edges, seeds = _influence(problem, unknown_set, batch_axes, owners or {})
    if mapping is not None:
        outputs = set(mapping.outputs) & unknown_set
        for function in mapping.inputs:
            if function in batch_axes:
                seeds.setdefault(batch_axes[function], set()).update(outputs)
    inherited: dict[FunctionSymbol, set[Variable]] = {
        symbol: set() for symbol in unknowns
    }
    for axis, starts in seeds.items():
        for symbol in _reached(starts, edges):
            inherited[symbol].add(axis)
    return {
        symbol: tuple(sorted(axes, key=lambda axis: str(axis.name)))
        for symbol, axes in inherited.items()
        if axes
    }
