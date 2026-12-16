"""normalize: rewrite a problem into the form the later passes expect.

Three rewrites, in this order:

1. Time lifting. A constraint written without time, such as a
Dirichlet condition `w = g on Gamma_D` for a function w(x, t), means "at every time".
Lifting makes that explicit by moving it to `Gamma_D x I`. Initial conditions are not
lifted: restricting to a time slice already removed t from their sides.
2. Operators are written with more basic ones (`Expr.expanded`): `lap(u, axes)`
   becomes `div(grad(u, axes), axes)`, so that -div(nu grad u) and -nu lap u are
   analysed the same way. Both give the same shape.
3. Residual form: `lhs REL rhs` becomes `lhs - rhs REL 0`. A right side that is already
   zero stays as it is, and a complementarity `lhs ⊥ rhs` is left alone, since its two
   sides are not a difference.

The original problem is never changed. `Normalized.origin[i]` is the constraint that
`Normalized.problem.constraints[i]` came from, for display.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from qewton.equations.expr import Apply, Expr, Const, OPS
from qewton.equations.diagnostics import Diagnostic, info, warning
from qewton.equations.geometry import Product, SetNode
from qewton.equations.model import Constraint, Relation, Problem


@dataclass(frozen=True)
class Normalized:
    """The rewritten problem, where each constraint came from, and what was done."""

    problem: Problem
    origin: tuple[Constraint, ...]
    diagnostics: tuple[Diagnostic, ...]


def _time_domains(problem: Problem) -> list[SetNode]:
    """The domains that live on the time coordinate alone, such as the interval I."""
    if problem.time is None:
        return []
    time = problem.time
    found = (node for node in problem.sets_with_factors() if node.is_domain_of(time))
    return sorted(found, key=lambda d: d.label)


def _needs_lift(constraint: Constraint, time) -> bool:
    # A slice fixes the time, so the constraint already holds at one time only.
    held_on = frozenset() if constraint.on is None else constraint.on.coordinates
    used = constraint.lhs.free_coordinates | constraint.rhs.free_coordinates
    return time in used and time not in held_on


def _lifted_set(on: SetNode | None, interval: SetNode) -> SetNode:
    return interval if on is None else Product((on, interval))


def _lift(problem: Problem) -> Normalized:
    """Lift the constraints that hold at every time onto a set with time."""
    if problem.time is None:
        return Normalized(problem, problem.constraints, ())

    time = problem.time
    todo = [c for c in problem.constraints if _needs_lift(c, time)]
    if not todo:
        return Normalized(problem, problem.constraints, ())

    intervals = _time_domains(problem)
    if len(intervals) != 1:
        reason = (
            "no interval on the time coordinate is declared"
            if not intervals
            else "several intervals on the time coordinate are declared"
        )
        found = [
            warning(
                f"Cannot lift the constraint to hold at all times: {reason}. "
                "Hold it on a product with the interval, e.g. Omega x I.",
                c,
            )
            for c in todo
        ]
        return Normalized(problem, problem.constraints, tuple(found))

    interval = intervals[0]
    constraints, diagnostics = [], []
    for constraint in problem.constraints:
        if constraint in todo:
            lifted = replace(constraint, on=_lifted_set(constraint.on, interval))
            diagnostics.append(
                info(f"Lifted to hold at all times: now on {lifted.on}.", constraint)
            )
            constraints.append(lifted)
        else:
            constraints.append(constraint)

    rewritten = replace(problem, constraints=tuple(constraints))
    return Normalized(rewritten, problem.constraints, tuple(diagnostics))


def _residual(constraint: Constraint) -> Constraint:
    rhs = constraint.rhs
    if constraint.rel is Relation.COMPLEMENTARITY or (
        isinstance(rhs, Const) and rhs.is_zero
    ):
        return constraint
    return replace(
        constraint,
        lhs=Apply(OPS.sub, (constraint.lhs, constraint.rhs)),
        rhs=Const(0),
    )


def _expanded(expr: Expr) -> Expr:
    """The node `expr` written with more basic operators (see `Expr.expanded`)."""
    return expr.expanded()


def _canonical(constraint: Constraint) -> Constraint:
    expanded = replace(
        constraint,
        lhs=constraint.lhs.transform(_expanded),
        rhs=constraint.rhs.transform(_expanded),
    )
    return _residual(expanded)


def normalize(problem: Problem) -> Normalized:
    """Lift constraints in time, expand operators such as the Laplacian and write
    residuals."""
    lifted = _lift(problem)
    constraints = tuple(_canonical(c) for c in lifted.problem.constraints)
    if constraints == lifted.problem.constraints:
        return lifted
    rewritten = replace(problem, constraints=constraints)
    return Normalized(rewritten, problem.constraints, lifted.diagnostics)
