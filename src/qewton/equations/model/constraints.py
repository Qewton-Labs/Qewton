"""Constraints: a relation between two expressions, holding on a set.

Build one with Eq, Le, Ge or Complementary, then attach the set with .on(...):

    Eq(-div(nu * grad(u, x), x), f).on(Omega)

Until .on(...) is called the result is a PendingConstraint, which Problem refuses.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum

from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import Const, FunctionSymbol, as_expr
from qewton.equations.expr.ops import ShapeError
from qewton.equations.geometry.sets import SetNode
from qewton.equations.printable import Printable


class Relation(Enum):
    """How the two sides of a constraint relate: lhs = rhs, lhs ≤ rhs, lhs ≥ rhs, or
    lhs ⊥ rhs (both non-negative and their product zero)."""

    EQ = "="
    LE = "<="
    GE = ">="
    COMPLEMENTARITY = "⊥"


@dataclass(frozen=True)
class Constraint(Printable):
    """`lhs rel rhs`, required at every point of `on`.

    `on=None` is a global constraint, e.g. a zero mean of the pressure: it holds once,
    and its sides must not depend on any coordinate.
    """

    lhs: Expr
    rel: Relation
    rhs: Expr
    on: SetNode | None
    name: str | None = None

    def __post_init__(self):
        if not isinstance(self.lhs, Expr) or not isinstance(self.rhs, Expr):
            raise TypeError("Both sides of a constraint must be expressions.")
        if not isinstance(self.rel, Relation):
            raise TypeError(f"Expected a Relation, got {self.rel!r}.")
        if self.on is not None and not isinstance(self.on, SetNode):
            raise TypeError(
                f"A constraint holds on a set or None, got {type(self.on).__name__}."
            )
        _check_sides(self.lhs, self.rhs)

    @property
    def sides(self) -> tuple[Expr, Expr]:
        return (self.lhs, self.rhs)

    def nodes(self) -> Iterator[Expr]:
        """Every node of both sides, depth first, the left side first."""
        for side in self.sides:
            yield from side.walk()

    def symbols(self) -> tuple[FunctionSymbol, ...]:
        """The functions in the constraint, in order of first appearance."""
        found = (s for side in self.sides for s in side.symbols())
        return tuple(dict.fromkeys(found))

    def sets(self) -> tuple[SetNode, ...]:
        """The set it holds on, then every set its sides refer to, without repeats."""
        found = [] if self.on is None else [self.on]
        found.extend(s for node in self.nodes() for s in node.sets())
        return tuple(dict.fromkeys(found))


def _check_sides(lhs: Expr, rhs: Expr) -> None:
    """Both sides must have one shape; a scalar constant may stand for any shape."""
    left, right = lhs.shape, rhs.shape
    if left is None or right is None or left == right:
        return
    if (isinstance(rhs, Const) and right == ()) or (
        isinstance(lhs, Const) and left == ()
    ):
        return
    raise ShapeError(f"The sides of a constraint have shapes {left} and {right}.")


@dataclass(frozen=True)
class PendingConstraint(Printable):
    """Both sides and the relation, waiting for the set they hold on."""

    lhs: Expr
    rel: Relation
    rhs: Expr

    def on(self, on: SetNode | None, name: str | None = None) -> Constraint:
        """The constraint holding on the set `on` (None: once, globally), labelled
        `name` in printouts if given."""
        return Constraint(self.lhs, self.rel, self.rhs, on, name)


def _pending(lhs: object, rel: Relation, rhs: object) -> PendingConstraint:
    return PendingConstraint(as_expr(lhs), rel, as_expr(rhs))


# Named after the math they build, which is why the names are capitalized.
# pylint: disable=invalid-name
def Eq(lhs: object, rhs: object) -> PendingConstraint:
    """lhs = rhs; attach the set with `.on(set)`. Sides are expressions or numbers."""
    return _pending(lhs, Relation.EQ, rhs)


def Le(lhs: object, rhs: object) -> PendingConstraint:
    """lhs ≤ rhs; attach the set with `.on(set)`."""
    return _pending(lhs, Relation.LE, rhs)


def Ge(lhs: object, rhs: object) -> PendingConstraint:
    """lhs ≥ rhs; attach the set with `.on(set)`."""
    return _pending(lhs, Relation.GE, rhs)


def Complementary(lhs: object, rhs: object) -> PendingConstraint:
    """lhs ⊥ rhs: lhs ≥ 0, rhs ≥ 0 and lhs · rhs = 0, e.g. contact; attach the set
    with `.on(set)`."""
    return _pending(lhs, Relation.COMPLEMENTARITY, rhs)
