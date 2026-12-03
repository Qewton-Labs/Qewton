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
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import NamedTuple

from qewton.config.variables import Variable
from qewton.equations.diagnostics import Diagnostic, info, warning
from qewton.equations.analysis.classification.facts import Fact
from qewton.equations.analysis.classification.rows import Region, Row
from qewton.equations.analysis.classification.spaces import SpaceKind, FunctionSpace
from qewton.equations.analysis.classification.traces import (
    ConditionTraces,
    TraceKind,
    occurrences,
)
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.expr.monomials import Monomial, expand, proportional, to_expr
from qewton.equations.geometry.coordinates import coordinate_factors
from qewton.equations.geometry.sets import (
    Boundary,
    Interface,
    Part,
    SetNode,
    unwrap_parts,
    boundary_of,
    factors,
    interface_of,
    spatial_domain,
)
from qewton.equations.model.constraints import Relation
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


class Count(NamedTuple):
    """The conditions given and needed on one boundary part, interface or initial
    order; compares equal to the tuple (given, needed)."""

    given: int
    needed: int

    def __str__(self) -> str:
        return f"({self.given}, {self.needed})"


@dataclass(frozen=True)
class Counted:
    """One count: its fact (value a `Count`), the warnings for unknowns whose
    conditions are off, and `missing`, the conditions needed but not given, summed
    per unknown (a surplus for one unknown does not offset a deficit of another)."""

    fact: Fact
    notes: list[Diagnostic] = field(default_factory=list)
    missing: int = 0


def spatial_dim(symbol: FunctionSymbol, time: Variable | None) -> int:
    """The number of spatial coordinates `symbol` depends on."""
    if symbol.inputs is None:
        return 0
    return sum(a.dim for a in coordinate_factors(symbol.inputs) if a != time)


@dataclass(frozen=True)
class ConditionData:
    """What the classification knows about one condition that is not a bulk equation.

    `traces` are its terms and principal unknown, `kind` its kind, `why` the reason
    for the kind, and `components` the number of scalar conditions it states for its
    principal unknown. `contact`
    holds, for an equality a · b = 0 whose factors are the non-negative sides of two
    inequalities on the same set ((u·n - g) σₙ = 0 next to u·n ≤ g and σₙ ≤ 0), the
    sides a and b: it is a complementarity written out, not an equality condition.
    """

    row: Row
    traces: ConditionTraces
    kind: ConditionKind
    why: str
    components: int
    contact: tuple[tuple[Monomial, ...], ...] = ()

    @property
    def unknown(self) -> FunctionSymbol | None:
        """The principal unknown, None for a condition on data only."""
        return self.traces.unknown

    @property
    def equality(self) -> bool:
        """Whether it is an equality condition, which the weak form may use."""
        return self.row.constraint.rel is Relation.EQ and not self.contact


class Context:
    """The data the condition passes share: the normalized problem and its rows, the
    first-guess space of each unknown (`spaces`; H1 for one in no bulk equation),
    the number of components of each unknown (`sizes`), the traces of each
    condition by constraint index, and the time."""

    def __init__(
        self,
        problem: Problem,
        rows: tuple[Row, ...],
        spaces: Mapping[FunctionSymbol, FunctionSpace],
        sizes: Mapping[FunctionSymbol, int],
        traces: Mapping[int, ConditionTraces],
    ) -> None:
        self.problem = problem
        self.rows = rows
        self.spaces = spaces
        self.sizes = sizes
        self.traces = traces
        self.time = problem.time
        self.unknowns = frozenset(sizes)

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
        not counted (see `transport_notes`)."""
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


def _is_periodic(row: Row, problem: Problem) -> bool:
    sets = factors(row.constraint.on)
    return any(p.second in sets for p in problem.periodic)


def _trace_kind(traces: ConditionTraces, context: Context) -> ConditionKind:
    """DIRICHLET, NEUMANN or ROBIN, from the traces of the principal unknown (which
    the caller ensures exists)."""
    assert traces.unknown is not None
    space = context.space(traces.unknown)
    essential = {space.is_essential(o.order, o.kind) for o in traces.of(traces.unknown)}
    if essential == {True, False}:
        return ConditionKind.ROBIN
    return ConditionKind.DIRICHLET if True in essential else ConditionKind.NEUMANN


def _components(row: Row, traces: ConditionTraces, context: Context) -> int:
    """The scalar conditions stated: n×u and tangential(u, n) have d components but
    fix d - 1; u·τ fixes the one it has."""
    if traces.unknown is None or traces.kind is not TraceKind.TANGENTIAL:
        return row.components
    dim = spatial_dim(traces.unknown, context.time)
    if dim < 2 or row.components % dim:
        return row.components
    return row.components // dim * (dim - 1)


_BY_REGION = {
    Region.GLOBAL: (ConditionKind.GLOBAL, "it holds without a set"),
    Region.INITIAL: (ConditionKind.INITIAL, "it fixes the unknown at the start time"),
}


def _kind_and_reason(
    row: Row, traces: ConditionTraces, context: Context
) -> tuple[ConditionKind, str]:
    if row.region in _BY_REGION:
        return _BY_REGION[row.region]
    if traces.unknown is None:
        return ConditionKind.DATA, "it has no unknown: a relation between data"
    kind = _trace_kind(traces, context)
    if row.region is Region.INTERFACE:
        return _interface_kind(kind)
    return _boundary_kind(row, traces, kind, context)


def _interface_kind(kind: ConditionKind) -> tuple[ConditionKind, str]:
    if kind is ConditionKind.DIRICHLET:
        return ConditionKind.INTERFACE_VALUE, (
            "it relates essential traces of the unknown across the interface"
        )
    return ConditionKind.INTERFACE_FLUX, (
        "it relates natural traces of the unknown across the interface"
    )


def _boundary_kind(
    row: Row, traces: ConditionTraces, kind: ConditionKind, context: Context
) -> tuple[ConditionKind, str]:
    if _is_periodic(row, context.problem):
        return ConditionKind.PERIODIC, "its set is declared periodic"
    space = context.space(traces.unknown)  # type: ignore[arg-type]
    name = traces.unknown.name  # type: ignore[union-attr]
    return kind, f"it states {_word(kind)} traces of {name} in {space.value}"


def _word(kind: ConditionKind) -> str:
    return {
        ConditionKind.DIRICHLET: "essential",
        ConditionKind.NEUMANN: "natural",
        ConditionKind.ROBIN: "essential and natural",
    }[kind]


def condition_data(context: Context) -> tuple[ConditionData, ...]:
    """The kind, traces and size of each constraint that is not a bulk equation."""
    found = []
    for row in context.rows:
        if row.region is Region.BULK:
            continue
        traces = context.traces[row.index]
        kind, why = _kind_and_reason(row, traces, context)
        components = _components(row, traces, context)
        found.append(ConditionData(row, traces, kind, why, components))
    return _with_contacts(found)


def _with_contacts(found: list[ConditionData]) -> tuple[ConditionData, ...]:
    """Mark the equalities that are complementarities written out (see `contact`)."""
    result = []
    for item in found:
        constraint = item.row.constraint
        if constraint.rel is Relation.EQ and constraint.on is not None:
            bounds = [
                _nonnegative(other)[0]
                for other in found
                if other.row.constraint.rel in (Relation.LE, Relation.GE)
                and other.row.constraint.on == constraint.on
            ]
            pair = _product_of(item, bounds)
            if pair:
                item = replace(item, contact=pair)
        result.append(item)
    return tuple(result)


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


def condition_kinds(data: tuple[ConditionData, ...]) -> tuple[Fact, ...]:
    """One fact per constraint that is not a bulk equation: its kind."""
    return tuple(
        Fact("condition", i.row.constraint, i.kind, i.why, (i.row.index,)) for i in data
    )


def _domains(context: Context) -> dict[SetNode, list[FunctionSymbol]]:
    """The unknowns of the bulk equations on each domain, in task order."""
    found: dict[SetNode, list[FunctionSymbol]] = {}
    for row in context.rows:
        if row.region is not Region.BULK:
            continue
        domain = unwrap_parts(spatial_domain(row.constraint.on, context.time))
        if domain is None:
            continue
        symbols = found.setdefault(domain, [])
        symbols.extend(s for s in row.orders if s not in symbols)
    return found


def _covers(part: Part | None, on: SetNode | None, problem: Problem) -> bool:
    """Whether a condition on `on` constrains the boundary part `part`."""
    sets = factors(on)
    if part is None or part in sets or any(isinstance(s, Boundary) for s in sets):
        return True
    return any(p.first == part and p.second in sets for p in problem.periodic)


def _nonnegative(item: ConditionData) -> list[tuple[Monomial, ...]]:
    """The expressions an inequality or a complementarity states to be
    non-negative (up to sign); the factors of a complementarity written out."""
    if item.contact:
        return list(item.contact)
    constraint = item.row.constraint
    keep = frozenset(item.row.orders)
    if constraint.rel is Relation.COMPLEMENTARITY:
        return [expand(constraint.lhs, keep), expand(constraint.rhs, keep)]
    difference = constraint.lhs - constraint.rhs
    return [expand(difference, keep)]


def _given(items: Iterable[ConditionData]) -> int:
    """The conditions stated: equalities and complementarities with their components;
    an inequality too, unless it is a side of a complementarity, as u ≥ 0 is of
    u ⊥ ∂ₙu (it states part of the same Signorini condition)."""
    items = list(items)
    pairs = [
        i for i in items if i.row.constraint.rel is Relation.COMPLEMENTARITY or i.contact
    ]
    stated = [side for pair in pairs for side in _nonnegative(pair)]
    total = 0
    for item in items:
        rel = item.row.constraint.rel
        if rel in (Relation.LE, Relation.GE):
            (bound,) = _nonnegative(item)
            if any(proportional(bound, side) for side in stated):
                continue
        total += item.components
    return total


def _count(
    rule: str,
    subject: object,
    per_unknown: list[tuple[str, list[ConditionData], int]],
) -> Counted:
    """One count for `subject` with the totals, and a warning for each unknown
    whose conditions (`used`) are not the `need` it has.

    `per_unknown` holds (name, used, need) for each unknown counted on `subject`.
    """
    counted = [(name, _given(used), need, used) for name, used, need in per_unknown]
    have = sum(c[1] for c in counted)
    need = sum(c[2] for c in counted)
    if len(counted) == 1:
        why = f"{have} given, {need} needed for {counted[0][0]}"
    else:
        detail = ", ".join(f"{name} {h} of {n}" for name, h, n, _ in counted)
        why = f"{have} given, {need} needed: {detail}"
    indices = tuple(sorted({i.row.index for c in counted for i in c[3]}))
    notes = [
        warning(f"On {subject}: {h} given, {n} needed for {name}.", subject)
        for name, h, n, _ in counted
        if h != n
    ]
    missing = sum(max(0, n - h) for _, h, n, _ in counted)
    return Counted(Fact(rule, subject, Count(have, need), why, indices), notes, missing)


def boundary_counts(data: tuple[ConditionData, ...], context: Context) -> list[Counted]:
    """Compare the boundary conditions given for each unknown with those it needs, on
    each part of the boundary of each domain. A boundary without any condition gets
    one warning instead of one per unknown."""
    found: list[Counted] = []
    for domain, symbols in _domains(context).items():
        boundary = Boundary(domain)
        here = [
            i
            for i in data
            if i.row.region is Region.BOUNDARY
            and boundary_of(i.row.constraint.on) == boundary
        ]
        counted = [
            s
            for s in symbols
            if not context.transport(s)
            and (context.need(s) or any(i.unknown == s for i in here))
        ]
        if not counted:
            continue
        results = _part_counts(boundary, counted, here, context)
        if not here:
            results = [replace(r, notes=[]) for r in results]
            results[0].notes.append(
                warning(f"No boundary conditions on {boundary}.", boundary)
            )
        found += results
    return found


def _part_counts(
    boundary: Boundary,
    counted: list[FunctionSymbol],
    here: list[ConditionData],
    context: Context,
) -> list[Counted]:
    """A count for each part of `boundary` (or the whole), over the unknowns."""
    problem = context.problem
    wholes = [p.parts for p in problem.partitions if p.whole == boundary]
    results = []
    for part in wholes[0] if wholes else (None,):
        covering = [i for i in here if _covers(part, i.row.constraint.on, problem)]
        per_unknown = [
            (
                str(symbol.variable.name),
                [i for i in covering if i.unknown == symbol],
                context.need(symbol),
            )
            for symbol in counted
        ]
        results.append(_count("boundary_count", part or boundary, per_unknown))
    return results


def _sides(interface: Interface, context: Context) -> tuple[set, set]:
    sides = []
    for side in (interface.first, interface.second):
        sides.append(
            {
                s
                for r in context.rows
                if r.region is Region.BULK
                and spatial_domain(r.constraint.on, context.time) == side
                for s in r.orders
            }
        )
    return sides[0], sides[1]


def interface_counts(data: tuple[ConditionData, ...], context: Context) -> list[Counted]:
    """Value and flux conditions for unknowns on both sides of each interface, and
    conditions of any kind for unknowns on one side."""
    return [
        found
        for interface in context.problem.interfaces
        for found in _interface_counts(interface, data, context)
    ]


def _interface_counts(
    interface: Interface, data: tuple[ConditionData, ...], context: Context
) -> list[Counted]:
    first, second = _sides(interface, context)
    needing = [s for s in context.sizes if context.need(s)]
    shared = [s for s in needing if s in first and s in second]
    single = [s for s in needing if (s in first) != (s in second)]
    on_it = [i for i in data if interface_of(i.row.constraint.on) == interface]
    results = []
    if shared:
        for kind in (ConditionKind.INTERFACE_VALUE, ConditionKind.INTERFACE_FLUX):
            per_unknown = [
                (
                    str(s.variable.name),
                    [i for i in on_it if i.kind is kind and i.unknown == s],
                    context.need(s),
                )
                for s in shared
            ]
            subject = f"{interface}, {kind.value}"
            results.append(_count("interface_count", subject, per_unknown))
    if single:
        # A condition that relates unknowns of the two sides (u2 = u1) is about
        # both, so the one-sided unknowns are counted together.
        pooled = (
            ", ".join(str(s.variable.name) for s in single),
            [i for i in on_it if i.unknown in single],
            sum(context.need(s) for s in single),
        )
        results.append(_count("interface_count", f"{interface}, conditions", [pooled]))
    return results


def _time_orders(
    context: Context, partner: Mapping[int, FunctionSymbol]
) -> dict[FunctionSymbol, int]:
    """The time order of each unknown in the equations it is paired with; for an
    unknown without a partner, its highest time order in any bulk equation."""
    orders: dict[FunctionSymbol, int] = {}
    paired = set(partner.values())
    for row in context.rows:
        if row.region is not Region.BULK:
            continue
        for symbol in row.orders:
            own = partner.get(row.index) == symbol or symbol not in paired
            order = row.time_order(symbol, context.time) if own else 0
            orders[symbol] = max(orders.get(symbol, 0), order)
    return orders


def _initial_data(context: Context) -> dict[tuple[FunctionSymbol, int], list[Row]]:
    """The initial conditions given for each unknown and time order."""
    given: dict[tuple[FunctionSymbol, int], list[Row]] = {}
    for row in context.rows:
        if row.region is Region.INITIAL:
            symbol = context.traces[row.index].unknown
            if symbol is not None:
                order = row.time_order(symbol, context.time)
                given.setdefault((symbol, order), []).append(row)
    return given


def _initial_count(
    symbol: FunctionSymbol, order: int, rows: list[Row], need: int
) -> Counted:
    have = sum(r.components for r in rows)
    subject = f"{symbol.name}, order {order}"
    why = f"{have} given, {need} needed"
    indices = tuple(r.index for r in rows)
    fact = Fact("initial_count", subject, Count(have, need), why, indices)
    notes = [] if have == need else [warning(f"On {subject}: {why}.", subject)]
    return Counted(fact, notes, max(0, need - have))


def initial_counts(
    context: Context, partner: Mapping[int, FunctionSymbol]
) -> list[Counted]:
    """Compare the initial data given per unknown and time order with what is needed:
    the orders below the unknown's time order, and none of the others. `partner`
    maps each bulk equation's index to the unknown it is paired with."""
    tops = _time_orders(context, partner)
    given = _initial_data(context)
    results = []
    for symbol, size in context.sizes.items():
        top = tops.get(symbol, 0)
        orders = sorted(set(range(top)) | {o for s, o in given if s == symbol})
        for order in orders:
            need = size if order < top else 0
            rows = given.get((symbol, order), [])
            results.append(_initial_count(symbol, order, rows, need))
    return results


def _fixes_value(row: Row, symbol: FunctionSymbol, context: Context) -> bool:
    """Whether `symbol` occurs undifferentiated (in space) in the row."""
    found = occurrences(row.constraint.lhs, frozenset({symbol}), context.time)
    found += occurrences(row.constraint.rhs, frozenset({symbol}), context.time)
    return any(o.order == 0 for o in found)


def constant_notes(
    data: tuple[ConditionData, ...], context: Context
) -> tuple[Diagnostic, ...]:
    """A note for each unknown that only appears differentiated, with no condition
    that fixes its value: a pure Neumann problem, or the pressure of a flow with
    velocity conditions everywhere. It is determined at most up to a constant."""
    periodic = {i.row.index for i in data if i.kind is ConditionKind.PERIODIC}
    notes = []
    for symbol in context.sizes:
        bulk = [r for r in context.rows if r.region is Region.BULK and symbol in r.orders]
        if not bulk or any(r.time_order(symbol, context.time) for r in bulk):
            continue
        fixing = [
            r
            for r in context.rows
            if symbol in r.orders
            and r.index not in periodic
            and r.region is not Region.INITIAL
            and _fixes_value(r, symbol, context)
        ]
        if not fixing:
            notes.append(
                info(
                    f"{symbol.variable.name} only appears differentiated and no "
                    "condition fixes its value: it is determined at most up to a "
                    "constant.",
                    symbol,
                )
            )
    return tuple(notes)


def transport_notes(context: Context) -> tuple[Diagnostic, ...]:
    """Remind that transported unknowns (see `Context.transport`) need data only
    where the flow enters, which is not checked; warn if there is none at all."""
    moved = [
        s
        for s in context.sizes
        if context.transport(s)
        and any(r.region is Region.BULK and s in r.orders for r in context.rows)
    ]
    if not moved:
        return ()
    names = ", ".join(s.name for s in moved)
    if context.problem.periodic or any(r.region is Region.BOUNDARY for r in context.rows):
        return (
            info(
                f"Transport equation for {names}: boundary data is only needed where "
                "the flow enters; the flow direction is not checked."
            ),
        )
    return (
        warning(
            f"Transport equation for {names} without inflow boundary data or "
            "periodicity."
        ),
    )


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
