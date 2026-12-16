"""Constraints: a relation between two expressions, holding on a set.

Build one with Eq, Le, Ge or Complementary, then attach the set with .on(...):

    Eq(-div(nu * grad(u, x), x), f).on(Omega)

Until .on(...) is called the result is a PendingConstraint, which Problem refuses.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from enum import Enum

from qewton.config.variables import Variable
from qewton.equations.expr import (
    Const,
    DerivativeOrders,
    Expr,
    FunctionSymbol,
    ShapeError,
    as_expr,
)
from qewton.equations.geometry import SetNode, Shape
from qewton.equations.printable import Printable


class Relation(Enum):
    """How the two sides of a constraint relate: lhs = rhs, lhs ≤ rhs, lhs ≥ rhs, or
    lhs ⊥ rhs (both non-negative and their product zero)."""

    EQ = "="
    LE = "<="
    GE = ">="
    COMPLEMENTARITY = "⊥"

    @property
    def bounds(self) -> bool:
        """Whether it bounds one side by the other: ≤ or ≥."""
        return self in (Relation.LE, Relation.GE)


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

    @property
    def factors(self) -> tuple[SetNode, ...]:
        """The factors of the set it holds on (see `SetNode.factors`); () for a
        global constraint."""
        return () if self.on is None else self.on.factors

    def spatial_factor(self, time: Variable | None) -> SetNode | None:
        """The factor of the set it holds on that is not the time interval of `time`
        (see `SetNode.spatial_factor`); None for a global constraint."""
        return None if self.on is None else self.on.spatial_factor(time)

    def derivative_orders(self) -> dict[FunctionSymbol, DerivativeOrders]:
        """How often each function is differentiated in either side, and along what
        (see `Expr.derivative_orders`)."""
        found: dict[FunctionSymbol, DerivativeOrders] = {}
        for side in self.sides:
            for symbol, orders in side.derivative_orders().items():
                seen = found.get(symbol)
                found[symbol] = orders if seen is None else seen.merged(orders)
        return found

    def nonlocal_coordinates(
        self, unknowns: Collection[FunctionSymbol]
    ) -> frozenset[Variable]:
        """The coordinates along which either side couples values of one of
        `unknowns` at distant points (see `Expr.nonlocal_coordinates`)."""
        return frozenset().union(*(s.nonlocal_coordinates(unknowns) for s in self.sides))

    def residual_terms(self) -> tuple[tuple[Expr, int], ...]:
        """The signed terms of `lhs - rhs` (see `Expr.signed_terms`), those of `rhs`
        with their sign flipped."""
        return (*self.lhs.signed_terms(), *self.rhs.signed_terms(-1))

    def sets(self) -> tuple[SetNode, ...]:
        """The set it holds on, then every set its sides refer to, without repeats."""
        found = [] if self.on is None else [self.on]
        found.extend(s for node in self.nodes() for s in node.sets())
        return tuple(dict.fromkeys(found))


def stands_for_any_shape(expr: Expr, shape: Shape | None) -> bool:
    """Whether a side `expr` of shape `shape` fits a side of any shape: a scalar
    constant does."""
    return isinstance(expr, Const) and shape == ()


def sides_shape(lhs: Expr, left: Shape, rhs: Expr, right: Shape) -> Shape | None:
    """The shape of both sides of a constraint, `lhs` of shape `left` and `rhs` of
    shape `right`: their shape if they have one, the other's if one stands for any
    shape; None if they do not fit."""
    if left == right or stands_for_any_shape(rhs, right):
        return left
    if stands_for_any_shape(lhs, left):
        return right
    return None


def _check_sides(lhs: Expr, rhs: Expr) -> None:
    """Both sides must have one shape, where both are known."""
    left, right = lhs.shape, rhs.shape
    if left is None or right is None:
        return
    if sides_shape(lhs, left, rhs, right) is None:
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
