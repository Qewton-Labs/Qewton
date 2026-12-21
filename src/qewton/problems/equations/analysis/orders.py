"""`OrdersAnalysis`: how often the unknowns are differentiated, and where values at
distant points are coupled."""

from __future__ import annotations

from collections.abc import Collection
from functools import reduce

from qewton.problems.equations.analysis.kinds import ConstraintKind, KindAnalysis
from qewton.problems.equations.analysis.normal_forms import NormalizationAnalysis
from qewton.problems.equations.analysis.report import Analysis, Report
from qewton.problems.equations.expressions import DerivativeOrders, FunctionSymbol
from qewton.problems.equations.geometry import coordinates_text
from qewton.problems.equations.problem import NormalConstraint


class OrdersAnalysis(Analysis):
    """The derivative orders of the unknowns, per constraint and over the bulk
    equations, and the nonlocal terms: an unknown under an integral, a mean or a
    shift.

    Attributes:
        orders (tuple of dict): One per constraint, in order: the
            `DerivativeOrders` of each unknown in it.
        nonlocal_along (tuple of frozenset of Variable): One per constraint, in
            order: the coordinates along which it couples values of an unknown at
            distant points.
        space_order (int): The highest spatial order of an unknown in a bulk
            equation.
        time_order (int): The highest time order of an unknown in a bulk equation;
            0 if stationary.
        is_nonlocal (bool): Whether a bulk equation is nonlocal in an unknown.
    """

    title = "derivative orders"

    def __init__(self, report: Report):
        super().__init__(report)
        unknowns = self.task.unknowns
        forms = report[NormalizationAnalysis].forms
        self.orders = tuple(_orders(form, unknowns) for form in forms)
        self.nonlocal_along = tuple(
            frozenset().union(*(t.expr.nonlocal_coordinates(unknowns) for t in f.terms))
            for f in forms
        )
        self._bulk = report[KindAnalysis].of_kind(ConstraintKind.BULK)

    def of(self, unknown: FunctionSymbol) -> DerivativeOrders:
        """The orders of an unknown over the bulk equations.

        Args:
            unknown: An unknown of the task.

        Returns:
            DerivativeOrders: Its orders; without paths if no bulk equation has it.
        """
        found = (self.orders[i][unknown] for i in self._bulk if unknown in self.orders[i])
        return reduce(DerivativeOrders.merged, found, DerivativeOrders.of(()))

    @property
    def space_order(self) -> int:
        time = self.task.problem.time
        return max((self.of(u).spatial(time) for u in self.task.unknowns), default=0)

    @property
    def time_order(self) -> int:
        time = self.task.problem.time
        return max((self.of(u).temporal(time) for u in self.task.unknowns), default=0)

    @property
    def is_nonlocal(self) -> bool:
        return any(self.nonlocal_along[i] for i in self._bulk)

    def __str__(self) -> str:
        lines = [f"{u}: {_orders_text(self.of(u))}" for u in self.task.unknowns]
        found = [
            f"{i} along {coordinates_text(along)}"
            for i, along in enumerate(self.nonlocal_along, start=1)
            if along
        ]
        lines.append(f"nonlocal: {'; '.join(found)}" if found else "local")
        return "\n".join(lines)


def _orders(
    form: NormalConstraint, unknowns: Collection[FunctionSymbol]
) -> dict[FunctionSymbol, DerivativeOrders]:
    # The orders of each unknown in a constraint, over all its terms.
    found: dict[FunctionSymbol, DerivativeOrders] = {}
    for term in form.terms:
        for symbol, orders in term.expr.derivative_orders().items():
            if symbol in unknowns:
                found[symbol] = (
                    found[symbol].merged(orders) if symbol in found else orders
                )
    return found


def _orders_text(orders: DerivativeOrders) -> str:
    # The order along each coordinate, e.g. "2 in x, 1 in t".
    if not orders.paths:
        return "in no bulk equation"
    by_coordinate = orders.by_coordinate
    if not by_coordinate:
        return "not differentiated"
    return ", ".join(f"{n} in {c.name}" for c, n in by_coordinate.items())
