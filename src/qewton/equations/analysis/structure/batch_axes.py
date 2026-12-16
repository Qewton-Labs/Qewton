"""Batch-axis propagation from varying data and geometry to unknowns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from qewton.config.variables import Variable
from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import SetNode
from qewton.equations.model import Constraint, Problem

if TYPE_CHECKING:
    from qewton.equations.model import LearnedMapping, Task


@dataclass(frozen=True)
class VaryingAxes:
    """The batch axis of each varying function and of each varying set."""

    functions: Mapping[FunctionSymbol, Variable]
    sets: Mapping[SetNode, Variable]

    @classmethod
    def of(cls, task: Task) -> VaryingAxes:
        """The batch axes of the varying functions and sets of `task`."""
        return cls(task.function_batch_axes, task.set_batch_axes)

    def of_constraint(self, problem: Problem, constraint: Constraint) -> set[Variable]:
        """The axes of the varying functions in `constraint` and of the varying sets
        its evaluation sets derive from."""
        axes = {self.functions[s] for s in constraint.symbols() if s in self.functions}
        for evaluated_on in constraint.sets():
            for varying_set, axis in self.sets.items():
                if evaluated_on.depends_on(varying_set, problem.partitions):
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


def _influence(
    problem: Problem,
    unknowns: frozenset[FunctionSymbol],
    varying: VaryingAxes,
    constraint_unknowns: Mapping[int, FunctionSymbol],
) -> tuple[
    dict[FunctionSymbol, set[FunctionSymbol]], dict[Variable, set[FunctionSymbol]]
]:
    """The dependence edges between unknowns (from s to every unknown whose
    constraint uses s), and the unknowns each axis starts at."""
    edges: dict[FunctionSymbol, set[FunctionSymbol]] = {s: set() for s in unknowns}
    seeds: dict[Variable, set[FunctionSymbol]] = {}
    for index, constraint in enumerate(problem.constraints):
        involved = set(constraint.symbols()) & unknowns
        determined = constraint_unknowns.get(index)
        # The unknown a constraint determines is reached even if it does not occur,
        # as the pressure of div u = 0.
        targets = {determined} if determined in unknowns else involved
        for symbol in involved:
            edges[symbol].update(targets - {symbol})
        for axis in varying.of_constraint(problem, constraint):
            seeds.setdefault(axis, set()).update(targets)
    return edges, seeds


def build_inherited_batch_axes(
    problem: Problem,
    unknowns: Sequence[FunctionSymbol],
    varying: VaryingAxes,
    constraint_unknowns: Mapping[int, FunctionSymbol] | None = None,
    mapping: LearnedMapping | None = None,
) -> dict[FunctionSymbol, tuple[Variable, ...]]:
    """Axes inherited by unknowns that depend on varying functions or sets.

    `problem` is the normalized problem, `varying` the parameter axis of each
    varying function and set, and `constraint_unknowns` the unknown each constraint
    determines, by index: the partner of a bulk equation, the principal unknown of a
    condition (see `AnalysisContext.constraint_unknowns`). `mapping`, the learned mapping
    of a learning task (`Task.mapping`), makes its outputs depend on its inputs, so
    the axes of the inputs seed the outputs.

    A varying function seeds the unknown of each constraint it occurs in. A varying
    set seeds the unknowns of the constraints whose evaluation set is derived from
    it, including sibling parts of a declared partition. An axis then passes from an
    unknown to the unknowns of the constraints that use it: a varying conductivity in
    a heat equation reaches the temperature, and the flow only if the temperature
    enters the flow equations. A constraint without an unknown it determines passes
    its axes to all its unknowns, and so does every constraint when
    `constraint_unknowns` is not given.

    Returns only inherited axes; a varying function keeps its own axis in
    ``task.batch_axes``. Axes are ordered by name for reproducible reports.
    """
    if not unknowns:
        return {}
    unknown_set = frozenset(unknowns)
    edges, seeds = _influence(problem, unknown_set, varying, constraint_unknowns or {})
    if mapping is not None:
        outputs = set(mapping.outputs) & unknown_set
        for function in mapping.inputs:
            if function in varying.functions:
                seeds.setdefault(varying.functions[function], set()).update(outputs)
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
