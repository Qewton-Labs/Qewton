"""Whether there are enough conditions, per unknown and place.

Boundaries. On every part of the boundary of its domain, an unknown needs as many
conditions as its space has essential trace components (see `needs.py`). A condition
counts for its principal unknown with its number of components, where n×u fixes d - 1
of d. A condition on the whole boundary counts for each part, and a periodic condition
for both of its parts. A complementarity states one condition per component, and an
inequality that is one of its sides is part of it: u ≥ 0, ∂ₙu ≥ 0, u ⊥ ∂ₙu is one
Signorini condition (`complementarities.stated`). Any other inequality, such as a
friction bound, is a condition of its own.

Interfaces. An interface needs, for each unknown on both sides, as many value
conditions and as many flux conditions as the unknown needs on a boundary; the
unknowns on one side only need, together, that many conditions of any kind (u2 = u1 is
about both).

Initial data. An unknown needs initial data for the orders 0 .. k - 1, where k is its
time order in the equation it is paired with (`pairing`); so the displacement in
Biot's equations, whose time derivative only appears in the flow equation, needs none.
Initial data of any other order is surplus.

Missing or surplus conditions are warnings, not errors: a problem may leave them out
on purpose, e.g. to fix them later in the solver.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

from qewton.equations.analysis.classification.complementarities import stated
from qewton.equations.analysis.classification.findings import Finding
from qewton.equations.analysis.classification.kinds import ConditionData, ConditionKind
from qewton.equations.analysis.classification.needs import UnknownNeeds
from qewton.equations.analysis.classification.rows import Region, Row
from qewton.equations.diagnostics import Diagnostic, warning
from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import Boundary, Interface, Part, SetNode
from qewton.equations.model import Problem


class Count(NamedTuple):
    """Conditions given and needed; compares equal to the tuple (given, needed)."""

    given: int
    needed: int

    def __str__(self) -> str:
        return f"({self.given}, {self.needed})"


class CountScope(Enum):
    """What a `ConditionCount` counts: boundary conditions on a part of a boundary,
    value or flux conditions on an interface for unknowns on both sides, conditions
    of any kind on an interface for unknowns on one side, or initial data of one
    time order."""

    BOUNDARY = Region.BOUNDARY.value
    INTERFACE_VALUE = ConditionKind.INTERFACE_VALUE.value
    INTERFACE_FLUX = ConditionKind.INTERFACE_FLUX.value
    INTERFACE = "conditions"
    INITIAL = Region.INITIAL.value

    @property
    def on_interface(self) -> bool:
        """Whether the count is of conditions on an interface."""
        return self in _INTERFACE_KINDS or self is CountScope.INTERFACE

    @property
    def kind(self) -> ConditionKind | None:
        """The kind of the conditions counted, None if conditions of several kinds
        count."""
        return _INTERFACE_KINDS.get(self)


_INTERFACE_KINDS = {
    CountScope.INTERFACE_VALUE: ConditionKind.INTERFACE_VALUE,
    CountScope.INTERFACE_FLUX: ConditionKind.INTERFACE_FLUX,
}


@dataclass(frozen=True)
class UnknownCount:
    """The conditions given and needed for `unknowns`: one unknown, or the unknowns
    of one side of an interface, which are counted together."""

    unknowns: tuple[FunctionSymbol, ...]
    given: int
    needed: int

    @property
    def names(self) -> str:
        return ", ".join(u.name for u in self.unknowns)

    @property
    def missing(self) -> int:
        """The conditions needed but not given."""
        return max(0, self.needed - self.given)


@dataclass(frozen=True)
class ConditionCount(Finding):
    """The conditions given and needed in one place, per unknown.

    `scope` says what is counted; `region` is the boundary part, boundary or
    interface (None for initial data), `order` the time order of initial data, and
    `per_unknown` the counts of the unknowns. `constraint_indices` holds the indices
    of the conditions counted.
    """

    scope: CountScope
    region: SetNode | None
    per_unknown: tuple[UnknownCount, ...]
    why: str
    constraint_indices: tuple[int, ...] = ()
    order: int | None = None

    @property
    def given(self) -> int:
        return sum(c.given for c in self.per_unknown)

    @property
    def needed(self) -> int:
        return sum(c.needed for c in self.per_unknown)

    @property
    def missing(self) -> int:
        """The conditions needed but not given, summed per unknown: a surplus for one
        unknown does not offset a deficit of another."""
        return sum(c.missing for c in self.per_unknown)

    @property
    def subject(self) -> object:
        if self.scope is CountScope.BOUNDARY:
            return self.region
        if self.scope is CountScope.INITIAL:
            return f"{self.per_unknown[0].names}, order {self.order}"
        return f"{self.region}, {self.scope.value}"

    @property
    def value(self) -> Count:
        return Count(self.given, self.needed)


# The unknowns counted together, the conditions counted for them, and their need.
Counted = tuple[tuple[FunctionSymbol, ...], list[ConditionData], int]


class ConditionCounter:
    """The condition counts of one normalized problem, each with its warnings.

    `rows` are the rows of `problem`, `conditions` the data of its conditions,
    `needs` what each unknown needs, and `partners` the unknown each bulk equation is
    paired with, by constraint index.
    """

    def __init__(
        self,
        problem: Problem,
        rows: tuple[Row, ...],
        conditions: tuple[ConditionData, ...],
        needs: UnknownNeeds,
        partners: Mapping[int, FunctionSymbol],
    ) -> None:
        self.problem = problem
        self.rows = rows
        self.conditions = conditions
        self.needs = needs
        self.partners = partners

    def counted(self) -> list[tuple[ConditionCount, tuple[Diagnostic, ...]]]:
        """The boundary, interface and initial counts, each with its warnings."""
        return self._boundary_counts() + self._interface_counts() + self._initial_counts()

    def _count(
        self,
        scope: CountScope,
        region: SetNode | None,
        per_unknown: list[Counted],
        order: int | None = None,
    ) -> tuple[ConditionCount, tuple[Diagnostic, ...]]:
        """The count in `region` and a warning for each unknown whose conditions are
        not the ones it needs."""
        counts = tuple(
            UnknownCount(unknowns, stated(used), need)
            for unknowns, used, need in per_unknown
        )
        have, need = sum(c.given for c in counts), sum(c.needed for c in counts)
        if len(counts) == 1:
            why = f"{have} given, {need} needed for {counts[0].names}"
        else:
            detail = ", ".join(f"{c.names} {c.given} of {c.needed}" for c in counts)
            why = f"{have} given, {need} needed: {detail}"
        indices = tuple(
            sorted({i.row.constraint_index for _, used, _ in per_unknown for i in used})
        )
        count = ConditionCount(scope, region, counts, why, indices, order)
        notes = tuple(
            warning(
                f"On {count.subject}: {c.given} given, {c.needed} needed for {c.names}.",
                count.subject,
            )
            for c in counts
            if c.given != c.needed
        )
        return count, notes

    # region Boundaries
    def _boundary_counts(self) -> list[tuple[ConditionCount, tuple[Diagnostic, ...]]]:
        """Compare the boundary conditions given for each unknown with those it
        needs, on each part of the boundary of each domain. A boundary without any
        condition gets one warning instead of one per unknown."""
        found = []
        for domain, symbols in self._domains().items():
            boundary = Boundary(domain)
            here = [
                i
                for i in self.conditions
                if i.row.region is Region.BOUNDARY
                and i.row.constraint.on is not None
                and i.row.constraint.on.containing_boundary == boundary
            ]
            counted = [
                s
                for s in symbols
                if not self.needs.transport(s)
                and (self.needs.need(s) or any(i.unknown == s for i in here))
            ]
            if counted:
                found += self._part_counts(boundary, counted, here)
        return found

    def _part_counts(
        self, boundary: Boundary, counted: list[FunctionSymbol], here: list[ConditionData]
    ) -> list[tuple[ConditionCount, tuple[Diagnostic, ...]]]:
        """A count for each part of `boundary` (or the whole), over the unknowns; a
        boundary without conditions gets one warning, on the first count."""
        partition = self.problem.partition_of(boundary)
        results = []
        for part in partition.parts if partition is not None else (None,):
            covering = [i for i in here if self._covers(part, i.row.constraint.on)]
            per_unknown: list[Counted] = [
                ((s,), [i for i in covering if i.unknown == s], self.needs.need(s))
                for s in counted
            ]
            count, notes = self._count(CountScope.BOUNDARY, part or boundary, per_unknown)
            if not here:
                first = not results
                notes = (
                    (warning(f"No boundary conditions on {boundary}.", boundary),)
                    if first
                    else ()
                )
            results.append((count, notes))
        return results

    def _covers(self, part: Part | None, on: SetNode | None) -> bool:
        """Whether a condition on `on` constrains the boundary part `part`."""
        sets = () if on is None else on.factors
        if (
            part is None
            or part in sets
            or any(s.on_boundary and s.whole == s for s in sets)
        ):
            return True
        return any(p.first == part and p.second in sets for p in self.problem.periodic)

    def _domains(self) -> dict[SetNode, list[FunctionSymbol]]:
        """The unknowns of the bulk equations on each domain, in task order."""
        found: dict[SetNode, list[FunctionSymbol]] = {}
        for row in self.rows:
            if row.region is not Region.BULK:
                continue
            factor = row.constraint.spatial_factor(self.problem.time)
            if factor is None:
                continue
            symbols = found.setdefault(factor.whole, [])
            symbols.extend(s for s in row.unknowns if s not in symbols)
        return found

    # endregion

    # region Interfaces
    def _interface_counts(self) -> list[tuple[ConditionCount, tuple[Diagnostic, ...]]]:
        """Value and flux conditions for unknowns on both sides of each interface,
        and conditions of any kind for unknowns on one side."""
        results = []
        for interface in self.problem.interfaces:
            first, second = self._sides(interface)
            needing = [s for s in self.needs.components if self.needs.need(s)]
            shared = [s for s in needing if s in first and s in second]
            single = [s for s in needing if (s in first) != (s in second)]
            on_it = [
                i
                for i in self.conditions
                if i.row.constraint.on is not None
                and i.row.constraint.on.containing_interface == interface
            ]
            if shared:
                results += self._shared_counts(interface, shared, on_it)
            if single:
                results.append(self._single_count(interface, single, on_it))
        return results

    def _shared_counts(
        self,
        interface: Interface,
        shared: list[FunctionSymbol],
        on_it: list[ConditionData],
    ) -> list[tuple[ConditionCount, tuple[Diagnostic, ...]]]:
        """The value and the flux count for the unknowns on both sides."""
        return [
            self._count(
                scope,
                interface,
                [
                    (
                        (s,),
                        [i for i in on_it if i.kind is kind and i.unknown == s],
                        self.needs.need(s),
                    )
                    for s in shared
                ],
            )
            for scope, kind in _INTERFACE_KINDS.items()
        ]

    def _single_count(
        self,
        interface: Interface,
        single: list[FunctionSymbol],
        on_it: list[ConditionData],
    ) -> tuple[ConditionCount, tuple[Diagnostic, ...]]:
        """The count of the unknowns on one side only, together: a condition that
        relates unknowns of the two sides (u2 = u1) is about both."""
        pooled: Counted = (
            tuple(single),
            [i for i in on_it if i.unknown in single],
            sum(self.needs.need(s) for s in single),
        )
        return self._count(CountScope.INTERFACE, interface, [pooled])

    def _sides(self, interface: Interface) -> tuple[set, set]:
        """The unknowns of the bulk equations on each side of `interface`."""
        time = self.problem.time
        first, second = (
            {
                s
                for r in self.rows
                if r.region is Region.BULK and r.constraint.spatial_factor(time) == side
                for s in r.unknowns
            }
            for side in (interface.first, interface.second)
        )
        return first, second

    # endregion

    # region Initial data
    def _initial_counts(self) -> list[tuple[ConditionCount, tuple[Diagnostic, ...]]]:
        """Compare the initial data given per unknown and time order with what is
        needed: the orders below the unknown's time order, and none of the others."""
        tops = self._time_orders()
        given: dict[tuple[FunctionSymbol, int], list[ConditionData]] = {}
        for item in self.conditions:
            if item.row.region is Region.INITIAL and item.unknown is not None:
                key = (item.unknown, item.row.time_order(item.unknown))
                given.setdefault(key, []).append(item)
        results = []
        for symbol, components in self.needs.components.items():
            top = tops.get(symbol, 0)
            orders = sorted(set(range(top)) | {o for s, o in given if s == symbol})
            for order in orders:
                need = components if order < top else 0
                per_unknown: list[Counted] = [
                    ((symbol,), given.get((symbol, order), []), need)
                ]
                results.append(self._count(CountScope.INITIAL, None, per_unknown, order))
        return results

    def _time_orders(self) -> dict[FunctionSymbol, int]:
        """The time order of each unknown in the equations it is paired with; for an
        unknown without a partner, its highest time order in any bulk equation."""
        orders: dict[FunctionSymbol, int] = {}
        paired = set(self.partners.values())
        for row in self.rows:
            if row.region is not Region.BULK:
                continue
            for symbol in row.unknowns:
                own = self.partners.get(row.constraint_index) == symbol
                order = row.time_order(symbol) if own or symbol not in paired else 0
                orders[symbol] = max(orders.get(symbol, 0), order)
        return orders

    # endregion
