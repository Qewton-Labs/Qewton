"""Boundary, initial and global conditions: their kinds, and whether there are enough.

Every condition is about one unknown, its principal unknown (see `traces`): the one
with the derivatives of highest order. ν∂ₙu − p n = h is about u, k(T)∂ₙT = q about T,
and (1 + c²)∂ₙμ = 0 about μ, with c in a coefficient.

Kinds. Whether a trace is essential or natural depends on the function space of the
unknown (`FunctionSpace.is_essential`): for u in Hᵏ the traces of order below k are
essential, for H(div) the normal trace, for H(curl) the tangential one, and for L2
none. A boundary condition is DIRICHLET (essential) if the occurrences of its
principal unknown are all essential traces, NEUMANN (natural) if they are all natural
and ROBIN if both occur; other unknowns in it are coupling data. For a second-order
equation this is "values against derivatives"; for the biharmonic equation ∂ₙu = 0 is
essential and Δu = 0 natural; a pressure in L2 is always natural, so a traction
condition is NEUMANN. A condition on the second set of a declared `Periodic` is
PERIODIC. Conditions on a time slice, or the history of a delay equation, are INITIAL;
conditions without a set are GLOBAL. Inequalities get a kind by the same rule.

Counts, per unknown. On every part of the boundary of its domain, an unknown needs as
many conditions as its space has essential trace components (`FunctionSpace.
conditions`): k per component for Hᵏ, one for H(div), d - 1 for H(curl), none for L2
or for an unknown with first derivatives only (transport, see `transport_notes`). A
condition counts for its principal unknown with its number of components, where n×u
fixes d - 1 of d. A condition on the whole boundary counts for each part, and a
periodic condition for both of its parts. A complementarity states one condition per
component, and an inequality that is one of its sides is part of it: u ≥ 0, ∂ₙu ≥ 0,
u ⊥ ∂ₙu is one Signorini condition. Any other inequality, such as a friction bound,
is a condition of its own.

An interface needs, for each unknown on both sides, as many value conditions and as
many flux conditions as the unknown needs on a boundary; the unknowns on one side only
need, together, that many conditions of any kind (u2 = u1 is about both).

An unknown needs initial data for the orders 0 .. k - 1, where k is its time order in
the equation it is paired with (`pairing`); so the displacement in Biot's equations,
whose time derivative only appears in the flow equation, needs none. Initial data of
any other order is surplus.

Missing or surplus conditions are warnings, not errors: a problem may leave them out
on purpose, e.g. to fix them later in the solver.

A boundary or interface condition without an unknown, such as g|Γ = 0 for data g,
is a relation between data (DATA): it is neither counted nor used by the weak form.

`ConditionAnalysis` computes all of it for one problem: the `ConditionData` of every
condition, the `ConditionCount`s and the notes about them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from functools import cached_property
from typing import NamedTuple

from qewton.config.variables import Variable
from qewton.equations.analysis.classification.facts import Finding, FindingKind
from qewton.equations.analysis.classification.rows import Region, Row
from qewton.equations.analysis.classification.spaces import FunctionSpace, SpaceKind
from qewton.equations.analysis.classification.traces import (
    ConditionTraces,
    TraceKind,
    occurrences,
)
from qewton.equations.diagnostics import Diagnostic, info, warning
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.expr.monomials import Monomial, expand, proportional, to_expr
from qewton.equations.geometry.coordinates import coordinate_factors
from qewton.equations.geometry.sets import (
    Boundary,
    Interface,
    Part,
    SetNode,
    boundary_of,
    factors,
    interface_of,
    spatial_domain,
    unwrap_parts,
)
from qewton.equations.model.constraints import Constraint, Relation
from qewton.equations.model.problem import Problem


class ConditionKind(Enum):
    """The kind of a constraint that is not a bulk equation (see the module
    docstring)."""

    DIRICHLET = "Dirichlet"
    NEUMANN = "Neumann"
    ROBIN = "Robin"
    PERIODIC = "periodic"
    INTERFACE_VALUE = "interface value"
    INTERFACE_FLUX = "interface flux"
    INITIAL = "initial"
    GLOBAL = "global"
    DATA = "data only"


@dataclass(frozen=True)
class ConditionData(Finding):
    """What the classification knows about one condition that is not a bulk equation.

    `traces` are its terms and principal unknown, `kind` its kind, `why` the reason
    for the kind, and `components` the number of scalar conditions it states for its
    principal unknown. `contact` holds, for an equality a · b = 0 whose factors are
    the non-negative sides of two inequalities on the same set ((u·n - g) σₙ = 0 next
    to u·n ≤ g and σₙ ≤ 0), the sides a and b: it is a complementarity written out,
    not an equality condition.
    """

    rule = FindingKind.CONDITION

    row: Row
    traces: ConditionTraces
    kind: ConditionKind
    why: str
    components: int
    contact: tuple[tuple[Monomial, ...], ...] = ()

    @property
    def subject(self) -> Constraint:
        return self.row.constraint

    @property
    def value(self) -> ConditionKind:
        return self.kind

    @property
    def constraints(self) -> tuple[int, ...]:
        return (self.row.index,)

    @property
    def unknown(self) -> FunctionSymbol | None:
        """The principal unknown, None for a condition on data only."""
        return self.traces.unknown

    @property
    def equality(self) -> bool:
        """Whether it is an equality condition, which the weak form may use."""
        return self.row.constraint.rel is Relation.EQ and not self.contact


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

    BOUNDARY = "boundary"
    INTERFACE_VALUE = "interface value"
    INTERFACE_FLUX = "interface flux"
    INTERFACE = "conditions"
    INITIAL = "initial"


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
    `per_unknown` the counts of the unknowns. `equations` holds the indices of the
    conditions counted.
    """

    scope: CountScope
    region: SetNode | None
    per_unknown: tuple[UnknownCount, ...]
    why: str
    equations: tuple[int, ...] = ()
    order: int | None = None

    @property
    def rule(self) -> FindingKind:  # type: ignore[override]
        return _COUNT_KINDS.get(self.scope, FindingKind.INTERFACE_COUNT)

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

    @property
    def constraints(self) -> tuple[int, ...]:
        return self.equations


_COUNT_KINDS = {
    CountScope.BOUNDARY: FindingKind.BOUNDARY_COUNT,
    CountScope.INITIAL: FindingKind.INITIAL_COUNT,
}


def spatial_dim(symbol: FunctionSymbol, time: Variable | None) -> int:
    """The number of spatial coordinates `symbol` depends on."""
    if symbol.inputs is None:
        return 0
    return sum(a.dim for a in coordinate_factors(symbol.inputs) if a != time)


def essential_traces(items: Iterable[ConditionData], symbol: FunctionSymbol) -> Counter:
    """How many components of each (order, kind) of trace of `symbol` the essential
    equality conditions among `items` fix."""
    fixed: Counter = Counter()
    for item in items:
        if not item.equality or item.kind is not ConditionKind.DIRICHLET:
            continue
        if item.unknown != symbol or item.traces.kind is None:
            continue
        fixed[(item.traces.order, item.traces.kind)] += item.components
    return fixed


_BY_REGION = {
    Region.GLOBAL: (ConditionKind.GLOBAL, "it holds without a set"),
    Region.INITIAL: (ConditionKind.INITIAL, "it fixes the unknown at the start time"),
}

_TRACE_WORDS = {
    ConditionKind.DIRICHLET: "essential",
    ConditionKind.NEUMANN: "natural",
    ConditionKind.ROBIN: "essential and natural",
}


class ConditionAnalysis:
    """The kinds and counts of the conditions of one normalized problem.

    `rows` are its rows, `spaces` the first-guess space of each unknown in a bulk
    equation (an unknown in none is taken as H1), `sizes` the number of components of
    each unknown, `traces` the traces and principal unknown of each condition by
    constraint index, and `partner` the unknown each bulk equation is paired with.
    `data`, `counts` and `diagnostics` hold the results.
    """

    def __init__(
        self,
        problem: Problem,
        rows: tuple[Row, ...],
        spaces: Mapping[FunctionSymbol, FunctionSpace],
        sizes: Mapping[FunctionSymbol, int],
        traces: Mapping[int, ConditionTraces],
        partner: Mapping[int, FunctionSymbol],
    ) -> None:
        self.problem = problem
        self.rows = rows
        self.spaces = spaces
        self.sizes = sizes
        self.traces = traces
        self.partner = partner
        self.time = problem.time

    # region What each unknown needs
    def space(self, symbol: FunctionSymbol) -> FunctionSpace:
        """The space of `symbol`; H1 if it is in no bulk equation."""
        return self.spaces.get(symbol, FunctionSpace.H1)

    def bulk_order(self, symbol: FunctionSymbol) -> int:
        """The highest spatial order of `symbol` in a bulk equation."""
        return max(
            (
                r.space_order(symbol, self.time)
                for r in self.rows
                if r.region is Region.BULK and symbol in r.orders
            ),
            default=0,
        )

    def transport(self, symbol: FunctionSymbol) -> bool:
        """Whether `symbol` has first derivatives only in a space with traces, as in
        a transport equation: it needs data only where the flow enters, which is
        not counted (see `_transport_notes`)."""
        space = self.space(symbol)
        return (
            space.kind is SpaceKind.H and space.order > 0 and self.bulk_order(symbol) < 2
        )

    def need(self, symbol: FunctionSymbol) -> int:
        """Boundary conditions per point; none for transport-like unknowns."""
        if self.transport(symbol):
            return 0
        return self.space(symbol).conditions(
            self.sizes[symbol], spatial_dim(symbol, self.time)
        )

    # endregion

    # region Condition data
    @cached_property
    def data(self) -> tuple[ConditionData, ...]:
        """The kind, traces and size of each constraint that is not a bulk equation."""
        found = []
        for row in self.rows:
            if row.region is Region.BULK:
                continue
            traces = self.traces[row.index]
            kind, why = self._kind_and_reason(row, traces)
            found.append(
                ConditionData(row, traces, kind, why, self._components(row, traces))
            )
        return self._with_contacts(found)

    def _kind_and_reason(
        self, row: Row, traces: ConditionTraces
    ) -> tuple[ConditionKind, str]:
        """The kind of the condition `row` and the reason for it."""
        if row.region in _BY_REGION:
            return _BY_REGION[row.region]
        if traces.unknown is None:
            return ConditionKind.DATA, "it has no unknown: a relation between data"
        kind = self._trace_kind(traces)
        if row.region is Region.INTERFACE:
            return self._interface_kind(kind)
        return self._boundary_kind(row, traces, kind)

    @staticmethod
    def _interface_kind(kind: ConditionKind) -> tuple[ConditionKind, str]:
        if kind is ConditionKind.DIRICHLET:
            return ConditionKind.INTERFACE_VALUE, (
                "it relates essential traces of the unknown across the interface"
            )
        return ConditionKind.INTERFACE_FLUX, (
            "it relates natural traces of the unknown across the interface"
        )

    def _boundary_kind(
        self, row: Row, traces: ConditionTraces, kind: ConditionKind
    ) -> tuple[ConditionKind, str]:
        if any(p.second in factors(row.constraint.on) for p in self.problem.periodic):
            return ConditionKind.PERIODIC, "its set is declared periodic"
        unknown = traces.unknown
        assert unknown is not None
        return kind, (
            f"it states {_TRACE_WORDS[kind]} traces of {unknown.name} in "
            f"{self.space(unknown).value}"
        )

    def _trace_kind(self, traces: ConditionTraces) -> ConditionKind:
        """DIRICHLET, NEUMANN or ROBIN, from the traces of the principal unknown."""
        unknown = traces.unknown
        assert unknown is not None
        space = self.space(unknown)
        essential = {space.is_essential(o.order, o.kind) for o in traces.of(unknown)}
        if essential == {True, False}:
            return ConditionKind.ROBIN
        return ConditionKind.DIRICHLET if True in essential else ConditionKind.NEUMANN

    def _components(self, row: Row, traces: ConditionTraces) -> int:
        """The scalar conditions stated: n×u and tangential(u, n) have d components
        but fix d - 1; u·τ fixes the one it has."""
        if traces.unknown is None or traces.kind is not TraceKind.TANGENTIAL:
            return row.components
        dim = spatial_dim(traces.unknown, self.time)
        if dim < 2 or row.components % dim:
            return row.components
        return row.components // dim * (dim - 1)

    @classmethod
    def _with_contacts(cls, found: list[ConditionData]) -> tuple[ConditionData, ...]:
        """Mark the equalities that are complementarities written out (see
        `ConditionData.contact`)."""
        result = []
        for item in found:
            constraint = item.row.constraint
            if constraint.rel is Relation.EQ and constraint.on is not None:
                bounds = [
                    cls._nonnegative(other)[0]
                    for other in found
                    if other.row.constraint.rel in (Relation.LE, Relation.GE)
                    and other.row.constraint.on == constraint.on
                ]
                pair = cls._product_of(item, bounds)
                if pair:
                    item = replace(item, contact=pair)
            result.append(item)
        return tuple(result)

    @staticmethod
    def _product_of(
        item: ConditionData, bounds: list[tuple[Monomial, ...]]
    ) -> tuple[tuple[Monomial, ...], ...]:
        """The two `bounds` whose product the equality states, or ()."""
        keep = frozenset(item.row.orders)
        constraint = item.row.constraint
        stated = expand(constraint.lhs - constraint.rhs, keep)
        for i, first in enumerate(bounds):
            for second in bounds[i + 1 :]:
                product = expand(to_expr(first) * to_expr(second), keep)
                if proportional(stated, product):
                    return (first, second)
        return ()

    @staticmethod
    def _nonnegative(item: ConditionData) -> list[tuple[Monomial, ...]]:
        """The expressions an inequality or a complementarity states to be
        non-negative (up to sign); the factors of a complementarity written out."""
        if item.contact:
            return list(item.contact)
        constraint = item.row.constraint
        keep = frozenset(item.row.orders)
        if constraint.rel is Relation.COMPLEMENTARITY:
            return [expand(constraint.lhs, keep), expand(constraint.rhs, keep)]
        return [expand(constraint.lhs - constraint.rhs, keep)]

    # endregion

    # region Counts
    @cached_property
    def _counted(self) -> tuple[tuple[ConditionCount, tuple[Diagnostic, ...]], ...]:
        """Each count with the warnings it gives."""
        return (
            *self._boundary_counts(),
            *self._interface_counts(),
            *self._initial_counts(),
        )

    @property
    def counts(self) -> tuple[ConditionCount, ...]:
        """The boundary, interface and initial counts."""
        return tuple(count for count, _ in self._counted)

    def _given(self, items: Iterable[ConditionData]) -> int:
        """The conditions stated: equalities and complementarities with their
        components; an inequality too, unless it is a side of a complementarity, as
        u ≥ 0 is of u ⊥ ∂ₙu (it states part of the same Signorini condition)."""
        items = list(items)
        pairs = [
            i
            for i in items
            if i.row.constraint.rel is Relation.COMPLEMENTARITY or i.contact
        ]
        stated = [side for pair in pairs for side in self._nonnegative(pair)]
        total = 0
        for item in items:
            if item.row.constraint.rel in (Relation.LE, Relation.GE):
                (bound,) = self._nonnegative(item)
                if any(proportional(bound, side) for side in stated):
                    continue
            total += item.components
        return total

    def _count(
        self,
        scope: CountScope,
        region: SetNode,
        per_unknown: list[tuple[tuple[FunctionSymbol, ...], list[ConditionData], int]],
    ) -> tuple[ConditionCount, tuple[Diagnostic, ...]]:
        """The count on `region` and a warning for each unknown whose conditions are
        not the ones it needs; `per_unknown` holds (unknowns, conditions, need)."""
        counted = tuple(
            UnknownCount(unknowns, self._given(used), need)
            for unknowns, used, need in per_unknown
        )
        have, need = sum(c.given for c in counted), sum(c.needed for c in counted)
        if len(counted) == 1:
            why = f"{have} given, {need} needed for {counted[0].names}"
        else:
            detail = ", ".join(f"{c.names} {c.given} of {c.needed}" for c in counted)
            why = f"{have} given, {need} needed: {detail}"
        indices = tuple(sorted({i.row.index for _, used, _ in per_unknown for i in used}))
        count = ConditionCount(scope, region, counted, why, indices)
        notes = tuple(
            warning(
                f"On {count.subject}: {c.given} given, {c.needed} needed for {c.names}.",
                count.subject,
            )
            for c in counted
            if c.given != c.needed
        )
        return count, notes

    def _boundary_counts(self) -> list[tuple[ConditionCount, tuple[Diagnostic, ...]]]:
        """Compare the boundary conditions given for each unknown with those it
        needs, on each part of the boundary of each domain. A boundary without any
        condition gets one warning instead of one per unknown."""
        found = []
        for domain, symbols in self._domains().items():
            boundary = Boundary(domain)
            here = [
                i
                for i in self.data
                if i.row.region is Region.BOUNDARY
                and boundary_of(i.row.constraint.on) == boundary
            ]
            counted = [
                s
                for s in symbols
                if not self.transport(s)
                and (self.need(s) or any(i.unknown == s for i in here))
            ]
            if not counted:
                continue
            results = self._part_counts(boundary, counted, here)
            if not here:
                none = (warning(f"No boundary conditions on {boundary}.", boundary),)
                results = [(results[0][0], none)] + [(c, ()) for c, _ in results[1:]]
            found += results
        return found

    def _part_counts(
        self, boundary: Boundary, counted: list[FunctionSymbol], here: list[ConditionData]
    ) -> list[tuple[ConditionCount, tuple[Diagnostic, ...]]]:
        """A count for each part of `boundary` (or the whole), over the unknowns."""
        wholes = [p.parts for p in self.problem.partitions if p.whole == boundary]
        results = []
        for part in wholes[0] if wholes else (None,):
            covering = [i for i in here if self._covers(part, i.row.constraint.on)]
            per_unknown = [
                ((s,), [i for i in covering if i.unknown == s], self.need(s))
                for s in counted
            ]
            results.append(
                self._count(CountScope.BOUNDARY, part or boundary, per_unknown)
            )
        return results

    def _covers(self, part: Part | None, on: SetNode | None) -> bool:
        """Whether a condition on `on` constrains the boundary part `part`."""
        sets = factors(on)
        if part is None or part in sets or any(isinstance(s, Boundary) for s in sets):
            return True
        return any(p.first == part and p.second in sets for p in self.problem.periodic)

    def _domains(self) -> dict[SetNode, list[FunctionSymbol]]:
        """The unknowns of the bulk equations on each domain, in task order."""
        found: dict[SetNode, list[FunctionSymbol]] = {}
        for row in self.rows:
            if row.region is not Region.BULK:
                continue
            domain = unwrap_parts(spatial_domain(row.constraint.on, self.time))
            if domain is None:
                continue
            symbols = found.setdefault(domain, [])
            symbols.extend(s for s in row.orders if s not in symbols)
        return found

    def _interface_counts(self) -> list[tuple[ConditionCount, tuple[Diagnostic, ...]]]:
        """Value and flux conditions for unknowns on both sides of each interface,
        and conditions of any kind for unknowns on one side."""
        results = []
        for interface in self.problem.interfaces:
            first, second = self._sides(interface)
            needing = [s for s in self.sizes if self.need(s)]
            shared = [s for s in needing if s in first and s in second]
            single = [s for s in needing if (s in first) != (s in second)]
            on_it = [
                i for i in self.data if interface_of(i.row.constraint.on) == interface
            ]
            if shared:
                for scope, kind in (
                    (CountScope.INTERFACE_VALUE, ConditionKind.INTERFACE_VALUE),
                    (CountScope.INTERFACE_FLUX, ConditionKind.INTERFACE_FLUX),
                ):
                    per_unknown = [
                        (
                            (s,),
                            [i for i in on_it if i.kind is kind and i.unknown == s],
                            self.need(s),
                        )
                        for s in shared
                    ]
                    results.append(self._count(scope, interface, per_unknown))
            if single:
                # A condition that relates unknowns of the two sides (u2 = u1) is about
                # both, so the one-sided unknowns are counted together.
                pooled = (
                    tuple(single),
                    [i for i in on_it if i.unknown in single],
                    sum(self.need(s) for s in single),
                )
                results.append(self._count(CountScope.INTERFACE, interface, [pooled]))
        return results

    def _sides(self, interface: Interface) -> tuple[set, set]:
        """The unknowns of the bulk equations on each side of `interface`."""
        first, second = (
            {
                s
                for r in self.rows
                if r.region is Region.BULK
                and spatial_domain(r.constraint.on, self.time) == side
                for s in r.orders
            }
            for side in (interface.first, interface.second)
        )
        return first, second

    def _initial_counts(self) -> list[tuple[ConditionCount, tuple[Diagnostic, ...]]]:
        """Compare the initial data given per unknown and time order with what is
        needed: the orders below the unknown's time order, and none of the others."""
        tops = self._time_orders()
        given: dict[tuple[FunctionSymbol, int], list[Row]] = {}
        for row in self.rows:
            symbol = (
                self.traces[row.index].unknown if row.region is Region.INITIAL else None
            )
            if symbol is not None:
                given.setdefault((symbol, row.time_order(symbol, self.time)), []).append(
                    row
                )
        results = []
        for symbol, size in self.sizes.items():
            top = tops.get(symbol, 0)
            orders = sorted(set(range(top)) | {o for s, o in given if s == symbol})
            for order in orders:
                rows = given.get((symbol, order), [])
                have, need = sum(r.components for r in rows), size if order < top else 0
                count = ConditionCount(
                    CountScope.INITIAL,
                    None,
                    (UnknownCount((symbol,), have, need),),
                    f"{have} given, {need} needed",
                    tuple(r.index for r in rows),
                    order,
                )
                notes = (
                    ()
                    if have == need
                    else (warning(f"On {count.subject}: {count.why}.", count.subject),)
                )
                results.append((count, notes))
        return results

    def _time_orders(self) -> dict[FunctionSymbol, int]:
        """The time order of each unknown in the equations it is paired with; for an
        unknown without a partner, its highest time order in any bulk equation."""
        orders: dict[FunctionSymbol, int] = {}
        paired = set(self.partner.values())
        for row in self.rows:
            if row.region is not Region.BULK:
                continue
            for symbol in row.orders:
                own = self.partner.get(row.index) == symbol or symbol not in paired
                order = row.time_order(symbol, self.time) if own else 0
                orders[symbol] = max(orders.get(symbol, 0), order)
        return orders

    # endregion

    # region Notes
    @cached_property
    def diagnostics(self) -> tuple[Diagnostic, ...]:
        """The warnings of the counts, then notes on transported unknowns and on
        unknowns fixed only up to a constant."""
        return (
            tuple(n for _, notes in self._counted for n in notes)
            + self._transport_notes()
            + self._constant_notes()
        )

    def _transport_notes(self) -> tuple[Diagnostic, ...]:
        """Remind that transported unknowns (see `transport`) need data only where
        the flow enters, which is not checked; warn if there is none at all."""
        moved = [
            s
            for s in self.sizes
            if self.transport(s)
            and any(r.region is Region.BULK and s in r.orders for r in self.rows)
        ]
        if not moved:
            return ()
        names = ", ".join(s.name for s in moved)
        if self.problem.periodic or any(r.region is Region.BOUNDARY for r in self.rows):
            return (
                info(
                    f"Transport equation for {names}: boundary data is only needed "
                    "where the flow enters; the flow direction is not checked."
                ),
            )
        return (
            warning(
                f"Transport equation for {names} without inflow boundary data or "
                "periodicity."
            ),
        )

    def _constant_notes(self) -> tuple[Diagnostic, ...]:
        """A note for each unknown that only appears differentiated, with no
        condition that fixes its value: a pure Neumann problem, or the pressure of a
        flow with velocity conditions everywhere. It is determined at most up to a
        constant."""
        periodic = {i.row.index for i in self.data if i.kind is ConditionKind.PERIODIC}
        notes = []
        for symbol in self.sizes:
            bulk = [
                r for r in self.rows if r.region is Region.BULK and symbol in r.orders
            ]
            if not bulk or any(r.time_order(symbol, self.time) for r in bulk):
                continue
            fixing = [
                r
                for r in self.rows
                if symbol in r.orders
                and r.index not in periodic
                and r.region is not Region.INITIAL
                and self._fixes_value(r, symbol)
            ]
            if not fixing:
                notes.append(
                    info(
                        f"{symbol.name} only appears differentiated and no condition "
                        "fixes its value: it is determined at most up to a constant.",
                        symbol,
                    )
                )
        return tuple(notes)

    def _fixes_value(self, row: Row, symbol: FunctionSymbol) -> bool:
        """Whether `symbol` occurs undifferentiated (in space) in the row."""
        found = occurrences(row.constraint.lhs, frozenset({symbol}), self.time)
        found += occurrences(row.constraint.rhs, frozenset({symbol}), self.time)
        return any(o.order == 0 for o in found)

    # endregion
