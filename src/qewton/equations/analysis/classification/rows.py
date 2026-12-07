"""The constraints of a task, one row each, with the data every classifier needs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from math import prod

from qewton.config.variables import Variable
from qewton.equations.model import constraint_shape, Constraint, Problem
from qewton.equations.expr import Expr, FunctionSymbol, Integral, Restrict
from qewton.equations.geometry import SetNode, Shape


class Region(Enum):
    """Where in the problem a constraint acts."""

    BULK = "bulk"
    BOUNDARY = "boundary"
    INTERFACE = "interface"
    INITIAL = "initial"
    GLOBAL = "global"


def _only_restricted(expr: Expr, on: SetNode, unknowns: frozenset) -> bool:
    """Whether every unknown in `expr` sits inside a restriction to `on`."""
    if isinstance(expr, Restrict) and expr.on == on:
        return True
    if isinstance(expr, FunctionSymbol):
        return expr not in unknowns
    return all(_only_restricted(c, on, unknowns) for c in expr.children())


def _set_region(parts: tuple[SetNode, ...]) -> Region | None:
    """The region a set shows by its factors alone, in the order they take priority."""
    tests = (
        (Region.INITIAL, lambda p: bool(p.sliced_coordinates)),
        (Region.INTERFACE, lambda p: p.containing_interface is not None),
        (Region.BOUNDARY, lambda p: p.on_boundary),
    )
    return next((r for r, test in tests if any(test(p) for p in parts)), None)


def _only_integrated(expr: Expr, unknowns: frozenset) -> bool:
    """Whether every unknown in `expr` sits inside an integral."""
    if isinstance(expr, Integral):
        return True
    if isinstance(expr, FunctionSymbol):
        return expr not in unknowns
    return all(_only_integrated(c, unknowns) for c in expr.children())


def _region(
    constraint: Constraint,
    time: Variable | None,
    unknowns: frozenset,
    evolution: frozenset,
) -> Region:
    """Where the constraint acts; `evolution` holds the time sets of the equations."""
    on = constraint.on
    if on is None:
        return Region.GLOBAL
    shown = _set_region(on.factors)
    if shown is not None:
        return shown
    sides = constraint.sides
    if any(s.contains(unknowns) for s in sides) and all(
        _only_integrated(s, unknowns) for s in sides
    ):
        # A functional of the unknowns, such as a total mass, at each time.
        return Region.GLOBAL
    # The history of a delay equation: u itself prescribed on a time set before the
    # interval the equations hold on, alone or times a spatial domain.
    held = on.factor_along(time)
    if (
        held is not None
        and held not in evolution
        and all(_only_restricted(s, on, unknowns) for s in sides)
    ):
        return Region.INITIAL
    return Region.BULK


@dataclass(frozen=True)
class Row:
    """A normalized constraint with its region, the orders of its unknowns and its
    component count.

    `space_orders` and `time_orders` hold, for each unknown in the constraint, its
    highest derivative order along the spatial coordinates and along the time
    coordinate of the problem (see `DerivativeOrders`); `components` is the number of
    scalar equations the constraint stands for.
    """

    constraint_index: int
    constraint: Constraint
    region: Region
    space_orders: dict[FunctionSymbol, int]
    time_orders: dict[FunctionSymbol, int]
    components: int

    @property
    def unknowns(self) -> tuple[FunctionSymbol, ...]:
        """The unknowns in the constraint, in order of first appearance."""
        return tuple(self.space_orders)

    def space_order(self, symbol: FunctionSymbol) -> int:
        """The highest spatial derivative order of `symbol`; 0 if it does not occur."""
        return self.space_orders.get(symbol, 0)

    def time_order(self, symbol: FunctionSymbol) -> int:
        """The highest time derivative order of `symbol`; 0 if it does not occur or
        the problem has no time."""
        return self.time_orders.get(symbol, 0)

    @property
    def top_space_order(self) -> int:
        """The highest spatial derivative order over the unknowns of the row."""
        return max(self.space_orders.values(), default=0)

    @property
    def top_time_order(self) -> int:
        """The highest time derivative order over the unknowns of the row."""
        return max(self.time_orders.values(), default=0)


def build_rows(
    problem: Problem,
    unknowns: Iterable[FunctionSymbol],
    shapes: Mapping[FunctionSymbol, Shape],
) -> tuple[Row, ...]:
    """One row per constraint of the normalized `problem`.

    `shapes` holds the output shape of every function; the component count of a row
    is the number of scalar equations its constraint stands for.
    """
    unknowns = frozenset(unknowns)
    time = problem.time
    evolution = frozenset(
        c.on.factor_along(time)
        for c in problem.constraints
        if c.on is not None
        and not all(_only_restricted(s, c.on, unknowns) for s in c.sides)
        and c.on.factor_along(time) is not None
    )
    result = []
    for index, constraint in enumerate(problem.constraints):
        orders = {
            s: o for s, o in constraint.derivative_orders().items() if s in unknowns
        }
        result.append(
            Row(
                index,
                constraint,
                _region(constraint, time, unknowns, evolution),
                {s: o.spatial(time) for s, o in orders.items()},
                {s: o.temporal(time) for s, o in orders.items()},
                prod(constraint_shape(constraint, shapes)),
            )
        )
    return tuple(result)
