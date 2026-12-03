"""structure: what the constraints look like, read off the expression trees.

- Derivative orders: for a constraint and a function, the highest derivative order
  of the function along each coordinate, e.g. {x: 2, t: 1} for the heat equation
  (`derivative_orders`, `constraint_orders`, `spatial_order`).
- Coupling along coordinates: the axes an unknown is differentiated, integrated or
  shifted along, and the axes along which nothing couples (`build_decoupled_axes`).
- The operator/source split: each constraint is cut into signed terms at its
  top-level sums (`residual_terms`). A term with an unknown belongs to the operator
  part, the others to the source part, and every term is labelled by how it depends
  on the unknowns (`split_constraint`).
- Batch placement: where each varying function enters that split.

The scalar coupling graph is in `structure/coupling.py`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum

from qewton.config.variables import Variable
from qewton.equations.expr.apply import Apply
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import Const, FunctionSymbol
from qewton.equations.expr.wrappers import Integral, Shift
from qewton.equations.expr.ops import OPS, Linearity
from qewton.equations.model.constraints import Constraint
from qewton.equations.model.problem import Problem
from qewton.equations.model.task import Task

Orders = dict[Variable, int]


def derivative_orders(expr: Expr) -> dict[FunctionSymbol, Orders]:
    """The highest derivative order of every function in `expr`, per coordinate.

    Orders add up along the path from the root to the function: lap(u, x) is order 2
    in x, and d(d(u, x), t) is order 1 in x and 1 in t. A function without derivatives
    maps to {}. Different occurrences keep their highest order, so d(u, x) + u * u is
    order 1 in x. A shift (a delay) is not a derivative and adds nothing.
    """
    found: dict[FunctionSymbol, Orders] = {}
    _collect(expr, {}, found)
    return found


def _collect(expr: Expr, above: Orders, found: dict[FunctionSymbol, Orders]) -> None:
    if isinstance(expr, FunctionSymbol):
        seen = found.setdefault(expr, {})
        for axis, order in above.items():
            seen[axis] = max(seen.get(axis, 0), order)
        return
    inner = above
    if isinstance(expr, Apply) and expr.op.takes_axes:
        inner = dict(above)
        for axis in expr.coordinates():
            inner[axis] = inner.get(axis, 0) + expr.op.order
    for child in expr.children():
        _collect(child, inner, found)


def constraint_orders(constraint: Constraint) -> dict[FunctionSymbol, Orders]:
    """`derivative_orders` over both sides of a constraint."""
    found: dict[FunctionSymbol, Orders] = {}
    for side in constraint.sides:
        _collect(side, {}, found)
    return found


def spatial_order(orders: Orders, time: Variable | None) -> int:
    """The highest order in `orders` along a coordinate other than `time`."""
    return max((o for axis, o in orders.items() if axis != time), default=0)


def unknown_orders(task: Task) -> tuple[dict[FunctionSymbol, Orders], ...]:
    """For each constraint of the task's problem as written (not normalized), the
    orders of the unknowns in it.

    Constraints without an unknown give {}. Functions that are not unknowns are left
    out.
    """
    unknowns = set(task.unknowns)
    return tuple(
        {s: o for s, o in constraint_orders(c).items() if s in unknowns}
        for c in task.problem.constraints
    )


def build_decoupled_axes(
    problem: Problem, unknowns: Iterable[FunctionSymbol]
) -> tuple[Variable, ...]:
    """Axes along which unknowns have no differential or nonlocal coupling.

    These are candidate independent directions: the equations of the (normalized)
    `problem` can be solved pointwise along such coordinates. An integral over an
    axis or a shift along it couples different points even without a derivative, so
    those axes are excluded.
    """
    unknowns = frozenset(unknowns)
    if not unknowns:
        return ()
    axes = {axis for symbol in unknowns for axis in symbol.coordinates()}
    coupled: set[Variable] = set()
    for constraint in problem.constraints:
        for side in constraint.sides:
            coupled |= differentiated_axes(side, unknowns) | nonlocal_axes(side, unknowns)
    return tuple(sorted(axes - coupled, key=lambda a: str(a.name)))


def differentiated_axes(expr: Expr, unknowns: frozenset[FunctionSymbol]) -> set[Variable]:
    """The coordinates some derivative in `expr` acting on one of `unknowns` is
    taken along."""
    return {
        axis
        for node in expr.walk()
        if isinstance(node, Apply)
        and node.op.takes_axes
        and node.operands[0].contains(unknowns)
        for axis in node.coordinates()
    }


def nonlocal_axes(expr: Expr, unknowns: frozenset[FunctionSymbol]) -> set[Variable]:
    """The coordinates along which `expr` couples distant values of one of `unknowns`:
    those an integral over them, or a shift along them, acts on."""
    coupled = set()
    for node in expr.walk():
        if isinstance(node, Integral):
            symbols = {s for s in node.expr.symbols() if s in unknowns}
            for symbol in symbols:
                coupled.update(axis.whole for axis in symbol.free_axes & node.over.axes)
        elif isinstance(node, Shift) and node.expr.contains(unknowns):
            coupled.add(node.axis.whole)
    return coupled


@dataclass(frozen=True)
class Term:
    """One signed term of a constraint, with how it depends on the unknowns."""

    expr: Expr
    sign: int
    linearity: Linearity

    def __str__(self) -> str:
        return f"{'+' if self.sign > 0 else '-'} {self.expr}  [{self.linearity}]"


@dataclass(frozen=True)
class Split:
    """A constraint cut into an operator part and a source part.

    `operator` holds the terms that contain an unknown, `source` the others.
    `linearity` is NONE without unknowns, NONLINEAR if any term is, and LINEAR
    otherwise (in the sense of a linear PDE: a linear operator plus a source).
    """

    operator: tuple[Term, ...]
    source: tuple[Term, ...]

    @property
    def linearity(self) -> Linearity:
        if not self.operator:
            return Linearity.NONE
        if any(term.linearity is Linearity.NONLINEAR for term in self.operator):
            return Linearity.NONLINEAR
        return Linearity.LINEAR


def signed_terms(expr: Expr, sign: int = 1) -> Iterator[tuple[Expr, int]]:
    """Cut `expr` at its top-level sums: each term with its sign (+1 or -1), the
    sign of the whole being `sign`."""
    if isinstance(expr, Apply) and expr.op is OPS.neg:
        yield from signed_terms(expr.operands[0], -sign)
    elif isinstance(expr, Apply) and expr.op in (OPS.add, OPS.sub):
        first, second = expr.operands
        yield from signed_terms(first, sign)
        yield from signed_terms(second, sign if expr.op is OPS.add else -sign)
    else:
        yield expr, sign


def residual_terms(constraint: Constraint) -> tuple[tuple[Expr, int], ...]:
    """The signed terms of `lhs - rhs`, those of `rhs` with their sign flipped."""
    return (*signed_terms(constraint.lhs), *signed_terms(constraint.rhs, -1))


def split_constraint(
    constraint: Constraint, unknowns: frozenset[FunctionSymbol]
) -> Split:
    """The terms of `lhs` and (with opposite sign) `rhs`, split by the unknowns.

    A term that is a zero constant is dropped. The sign of a right-hand term is
    flipped, so the terms read as `sum of terms rel 0`.
    """
    operator, source = [], []
    for expr, sign in residual_terms(constraint):
        if isinstance(expr, Const) and expr.is_zero:
            continue
        term = Term(expr, sign, expr.linearity(unknowns))
        (operator if expr.contains(unknowns) else source).append(term)
    return Split(tuple(operator), tuple(source))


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
    differentiated = set(symbol.coordinates()) & differentiated_axes(
        expr, frozenset({symbol})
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
