"""structure: what the constraints look like, read off the expression trees.

- Coupling along coordinates: the axes along which no unknown is differentiated,
  integrated or shifted (`build_decoupled_axes`); the expressions say which
  coordinates they differentiate along and couple distant points along
  (`Expr.differentiated_coordinates`, `Expr.nonlocal_coordinates`).
- The operator/source split: each constraint is cut into signed terms at its
  top-level sums (`Constraint.residual_terms`). A term with an unknown belongs to
  the operator part, the others to the source part, and every term is labelled by
  how it depends on the unknowns (`split_constraint`).

Derivative orders are read with `Expr.derivative_orders`. The scalar coupling graph
is in `structure/coupling.py`, and where varying functions enter the split in
`structure/batching.py`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from qewton.config.variables import Variable
from qewton.equations.expr import Const, Expr, FunctionSymbol, Linearity
from qewton.equations.model import Constraint, Problem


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
            coupled |= side.differentiated_coordinates(unknowns)
            coupled |= side.nonlocal_coordinates(unknowns)
    return tuple(sorted(axes - coupled, key=lambda a: str(a.name)))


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


def split_constraint(
    constraint: Constraint, unknowns: frozenset[FunctionSymbol]
) -> Split:
    """The terms of `lhs` and (with opposite sign) `rhs`, split by the unknowns.

    A term that is a zero constant is dropped. The sign of a right-hand term is
    flipped, so the terms read as `sum of terms rel 0`.
    """
    operator, source = [], []
    for expr, sign in constraint.residual_terms():
        if isinstance(expr, Const) and expr.is_zero:
            continue
        term = Term(expr, sign, expr.linearity(unknowns))
        (operator if expr.contains(unknowns) else source).append(term)
    return Split(tuple(operator), tuple(source))
