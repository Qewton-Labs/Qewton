"""The constraints of a task, one row each, with the data every classifier needs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from math import prod

from qewton.config.variables import Variable
from qewton.equations.analysis.prepare.infer import constraint_shape
from qewton.equations.analysis.structure.structure import (
    Orders,
    constraint_orders,
    spatial_order,
)
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.expr.wrappers import Integral, Restrict
from qewton.equations.geometry.sets import (
    Interface,
    SetNode,
    Slice,
    factor_along,
    factors,
    lies_on_boundary,
)
from qewton.equations.expr.ops import Shape
from qewton.equations.model.constraints import Constraint
from qewton.equations.model.problem import Problem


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
        (Region.INITIAL, lambda p: isinstance(p, Slice)),
        (Region.INTERFACE, lambda p: isinstance(p, Interface)),
        (Region.BOUNDARY, lies_on_boundary),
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
    shown = _set_region(factors(on))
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
    held = factor_along(on, time)
    if (
        held is not None
        and held not in evolution
        and all(_only_restricted(s, on, unknowns) for s in sides)
    ):
        return Region.INITIAL
    return Region.BULK


@dataclass(frozen=True)
class Row:
    """A normalized constraint with its region, unknown orders and component count."""

    index: int
    constraint: Constraint
    region: Region
    orders: dict[FunctionSymbol, Orders]
    components: int

    def space_order(self, symbol: FunctionSymbol, time: Variable | None) -> int:
        """The highest derivative order of `symbol` along the coordinates other than
        `time` (the problem's time coordinate, or None)."""
        return spatial_order(self.orders.get(symbol, {}), time)

    def time_order(self, symbol: FunctionSymbol, time: Variable | None) -> int:
        """The derivative order of `symbol` along `time`; 0 without time."""
        return self.orders.get(symbol, {}).get(time, 0) if time is not None else 0

    def top_space_order(self, time: Variable | None) -> int:
        """The highest spatial derivative order over the unknowns of the row."""
        return max((self.space_order(s, time) for s in self.orders), default=0)

    def top_time_order(self, time: Variable | None) -> int:
        """The highest time derivative order over the unknowns of the row."""
        return max((self.time_order(s, time) for s in self.orders), default=0)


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
        factor_along(c.on, time)
        for c in problem.constraints
        if not all(_only_restricted(s, c.on, unknowns) for s in c.sides)  # type: ignore
        and factor_along(c.on, time) is not None
    )
    result = []
    for index, constraint in enumerate(problem.constraints):
        orders = {s: o for s, o in constraint_orders(constraint).items() if s in unknowns}
        count = prod(constraint_shape(constraint, shapes))
        region = _region(constraint, time, unknowns, evolution)
        result.append(Row(index, constraint, region, orders, count))
    return tuple(result)
