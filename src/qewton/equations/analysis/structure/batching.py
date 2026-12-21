"""Batching: what each parameter axis of a task does to the problem.

A varying function or set adds a parameter axis, one entry per instance. For each of
them `build_batching` says where it enters the equations (its `BatchPlacement`s in
the operator/source split of each constraint), how (the mode), and which unknowns
end up depending on it. Instances never couple: a parameter axis appears in
no expression, so there is no derivative, integral or shift along it, and the
instances can always be solved independently.

The mode only describes the structure. What to do with it, such as factoring the
operator once, is decided by the approaches of `qewton.problems.fingerprint`, on
the tasks of `qewton.problems.equations`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from qewton.config.variables import Variable
from qewton.equations.diagnostics import Diagnostic, warning
from qewton.equations.analysis.structure.structure import Split
from qewton.equations.expr import Expr, FunctionSymbol, Linearity
from qewton.equations.geometry import SetNode
from qewton.equations.model import Task


class SplitPart(str, Enum):
    """The part of a constraint's split a term belongs to."""

    OPERATOR = "operator"
    SOURCE = "source"


@dataclass(frozen=True)
class BatchPlacement:
    """Where one varying function enters one normalized constraint: in which part,
    whether it separates there (`affine`), and whether the constraint is an
    inequality."""

    constraint_index: int
    symbol: FunctionSymbol
    part: SplitPart
    affine: bool
    inequality: bool = False


def _affine_in(expr: Expr, symbol: FunctionSymbol) -> bool:
    """Whether `expr` separates as the varying symbol times a term independent of it:
    linear in it, and not differentiated along one of its own inputs."""
    nonlinear = expr.linearity(frozenset({symbol})) is Linearity.NONLINEAR
    differentiated = set(symbol.coordinates()) & expr.differentiated_coordinates(
        (symbol,)
    )
    return not nonlinear and not differentiated


def build_batch_placement(
    splits: Sequence[Split],
    varying: Sequence[FunctionSymbol],
    inequalities: Iterable[int] = (),
) -> tuple[BatchPlacement, ...]:
    """Locate the `varying` functions in the operator/source split of each constraint.

    `splits` holds one split per normalized constraint, and `inequalities` the
    indices of the constraints that are inequalities or complementarities; a
    placement in one of them is marked `inequality`. One result is returned per
    (constraint, varying function, part). A symbol can occur in both parts or in
    several terms of one part. In that case `affine` is true only if all its terms in
    that part separate from the rest of the expression.

    Varying sets are not listed: they change the constraint's geometry rather than
    appearing as expression symbols. A varying function differentiated along one of
    its declared input axes is not separable. Thus `div(nu * grad(u, x), x)` is affine
    in `nu` when `nu` is spatially constant, but not when `nu` depends on `x`.
    """
    unequal = set(inequalities)
    results = []
    for index, constraint_split in enumerate(splits):
        for symbol in varying:
            for part, terms in (
                (SplitPart.OPERATOR, constraint_split.operator),
                (SplitPart.SOURCE, constraint_split.source),
            ):
                uses = [term.expr for term in terms if term.expr.contains((symbol,))]
                if uses:
                    results.append(
                        BatchPlacement(
                            index,
                            symbol,
                            part,
                            all(_affine_in(expr, symbol) for expr in uses),
                            index in unequal,
                        )
                    )
    return tuple(results)


class BatchMode(Enum):
    """How a parameter enters: only the source, the operator (affinely or not), an
    inequality (an obstacle or a bound, which moves the active set), the geometry,
    only as an input of a learned mapping (no equation says how), or nothing."""

    SOURCE_ONLY = "source only"
    MAPPING = "input of the learned mapping"
    INEQUALITY = "inequality"
    OPERATOR_AFFINE = "operator, affine"
    OPERATOR_NONLINEAR = "operator, not separable"
    GEOMETRY = "geometry"
    UNUSED = "unused"


@dataclass(frozen=True)
class BatchEntry:
    """One parameter axis.

    `owner` is the varying function or set. `placements` locate a function in the
    operator and source parts of the normalized constraints (a varying set has none),
    and `reaches` lists the unknowns that depend on the axis.
    """

    axis: Variable
    owner: FunctionSymbol | SetNode
    mode: BatchMode
    placements: tuple[BatchPlacement, ...]
    reaches: tuple[FunctionSymbol, ...]

    @property
    def constraint_indices(self) -> tuple[int, ...]:
        """The indices of the normalized constraints the owner occurs in."""
        return tuple(sorted({p.constraint_index for p in self.placements}))

    def __str__(self) -> str:
        where = ", ".join(f"C{i + 1}" for i in self.constraint_indices)
        reaches = ", ".join(s.name for s in self.reaches) or "no unknown"
        place = f" in {where}" if where else ""
        return (
            f"{self.axis.name} ({self.owner}): {self.mode.value}{place}; "
            f"reaches {reaches}"
        )


@dataclass(frozen=True)
class Batching:
    entries: tuple[BatchEntry, ...]
    diagnostics: tuple[Diagnostic, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.entries)

    def __str__(self) -> str:
        if not self.entries:
            return "no batch axes"
        lines = [str(entry) for entry in self.entries]
        lines.append("instances are independent: parallel over the batch")
        return "\n".join(lines)


def _function_mode(placements: tuple[BatchPlacement, ...], learned: bool) -> BatchMode:
    """The mode of a varying function from where it enters; `learned` says it is an
    input of the task's learned mapping."""
    operator = [p for p in placements if p.part is SplitPart.OPERATOR]
    if not placements:
        return BatchMode.MAPPING if learned else BatchMode.UNUSED
    if any(p.inequality for p in placements):
        return BatchMode.INEQUALITY
    if not operator:
        return BatchMode.SOURCE_ONLY
    if all(p.affine for p in operator):
        return BatchMode.OPERATOR_AFFINE
    return BatchMode.OPERATOR_NONLINEAR


def build_batching(
    task: Task,
    inherited: Mapping[FunctionSymbol, tuple[Variable, ...]],
    placements: tuple[BatchPlacement, ...],
) -> Batching:
    """One entry per parameter axis of `task`, ordered by axis name.

    `inherited` holds the batch axes each unknown inherits and `placements` where
    each varying function enters the normalized constraints.
    """

    def reaching(axis: Variable) -> tuple[FunctionSymbol, ...]:
        return tuple(s for s in task.unknowns if axis in inherited.get(s, ()))

    entries = [
        BatchEntry(axis, varying_set, BatchMode.GEOMETRY, (), reaching(axis))
        for varying_set, axis in task.set_batch_axes.items()
    ]
    for function, axis in task.function_batch_axes.items():
        own = tuple(p for p in placements if p.symbol is function)
        learned = task.mapping is not None and function in task.mapping.inputs
        mode = _function_mode(own, learned)
        entries.append(BatchEntry(axis, function, mode, own, reaching(axis)))
    entries.sort(key=lambda entry: str(entry.axis.name))
    notes = [
        warning(f"{entry.owner} varies but occurs in no constraint.", entry.owner)
        for entry in entries
        if entry.mode is BatchMode.UNUSED
    ]
    return Batching(tuple(entries), tuple(notes))
