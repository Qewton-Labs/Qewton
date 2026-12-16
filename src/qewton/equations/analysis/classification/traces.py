"""Traces: what a boundary condition fixes, and what a boundary integral is tested with.

A trace of an unknown u on a boundary has an order (how often u is differentiated)
and a kind:

- FULL: all components, e.g. u, ∇u or Δu restricted to the boundary;
- NORMAL: the part along the normal, e.g. u·n, or ∂ₙu = ∇u·n for a scalar u;
- TANGENTIAL: the part across it: n×u, tangential(u, n) = u - (u·n) n in any
  dimension, or u·τ with the tangent τ of a two-dimensional domain.

The kind of an occurrence of u in a condition is read from the path to it: inside
`dot` or `inner` with the normal it is NORMAL; inside `cross` with the normal, `dot`
or `inner` with the tangent, or `tangential` it is TANGENTIAL; else FULL. The
outermost of these decides: in (σn)·τ the ·n is the direction of the derivative, and
the condition is on the tangential components. Whether a trace is essential or
natural is a question for the function space of u (`FunctionSpace.is_essential`).

A condition is a sum of terms, as it is written. The principal occurrences of a term
are those of highest derivative order: in (1 + c²)·∂ₙμ that is μ, and c is a
coefficient; in ∂ₙ(c³ − ε²Δc) it is the third-order trace, and the lower-order traces
belong to the same flux. The principal unknown of a condition is the one with the
highest principal order; it is the unknown the condition is about. Separate terms of
it, as in ∂ₙu + k u, are separate traces: that condition is Robin.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from enum import Enum

from qewton.config.variables import Variable
from qewton.equations.expr import (
    Apply,
    Expr,
    FrameVector,
    FunctionSymbol,
    Normal,
    Tangent,
    expand,
    OPS,
    Operator,
)
from qewton.equations.model import Constraint
from qewton.equations.analysis.classification.rows import Region, Row

_LOG = logging.getLogger(__name__)


class TraceKind(Enum):
    """Which components of a trace a condition states (see the module docstring)."""

    FULL = "full"
    NORMAL = "normal"
    TANGENTIAL = "tangential"


@dataclass(frozen=True)
class Occurrence:
    """One occurrence of an unknown: its spatial derivative order and trace kind."""

    symbol: FunctionSymbol
    order: int
    kind: TraceKind


# The trace kind an operator selects with a normal or tangent as one argument: u·n is
# normal; n×u, u·τ and tangential(u, n) are tangential.
_SELECTED_BY = {
    (OPS.dot, Normal): TraceKind.NORMAL,
    (OPS.inner, Normal): TraceKind.NORMAL,
    (OPS.cross, Normal): TraceKind.TANGENTIAL,
    (OPS.tangential, Normal): TraceKind.TANGENTIAL,
    (OPS.dot, Tangent): TraceKind.TANGENTIAL,
    (OPS.inner, Tangent): TraceKind.TANGENTIAL,
    (OPS.cross, Tangent): TraceKind.TANGENTIAL,
}


def _frame_kind(op: Operator, args: tuple[Expr, ...]) -> TraceKind | None:
    """The trace kind `op` selects with its frame-vector arguments (see
    `_SELECTED_BY`), tangential before normal; None if it selects none."""
    selected = {_SELECTED_BY.get((op, type(arg))) for arg in args}
    return next(
        (kind for kind in (TraceKind.TANGENTIAL, TraceKind.NORMAL) if kind in selected),
        None,
    )


def _walk(
    expr: Expr,
    unknowns: frozenset[FunctionSymbol],
    time: Variable | None,
    order: int,
    kind: TraceKind,
) -> Iterator[Occurrence]:
    if isinstance(expr, FunctionSymbol):
        if expr in unknowns:
            yield Occurrence(expr, order, kind)
        return
    if isinstance(expr, Apply):
        args = expr.operands
        step = expr.differentiation()
        if step is not None:
            order += step.spatial(time)
        elif (selected := _frame_kind(expr.op, args)) is not None:
            # The outermost selection says which components are constrained: in
            # tangential(∂ₙu, n) or (σn)·τ the inner ·n is the derivative direction.
            inner = selected if kind is TraceKind.FULL else kind
            for arg in args:
                if not isinstance(arg, FrameVector):
                    yield from _walk(arg, unknowns, time, order, inner)  # type: ignore
            return
        for arg in args:
            yield from _walk(arg, unknowns, time, order, kind)  # type: ignore
        return
    for child in expr.children():
        yield from _walk(child, unknowns, time, order, kind)


def occurrences(
    expr: Expr, unknowns: frozenset[FunctionSymbol], time: Variable | None
) -> tuple[Occurrence, ...]:
    """Every occurrence of an unknown in `expr`, with its order and trace kind."""
    return tuple(_walk(expr, unknowns, time, 0, TraceKind.FULL))


def principal(
    term: Expr, unknowns: frozenset[FunctionSymbol], time: Variable | None
) -> tuple[Occurrence, ...]:
    """The occurrences of highest order in a term; the rest are coefficients."""
    found = occurrences(term, unknowns, time)
    if not found:
        return ()
    top = max(o.order for o in found)
    return tuple(o for o in found if o.order == top)


@dataclass(frozen=True)
class ConditionTraces:
    """The traces of one condition.

    `terms` are the signed terms of `lhs - rhs`; `principal` holds the principal
    occurrences of each term (empty for data), and `unknown` is the principal unknown
    of the condition, or None if it has no unknown.
    """

    terms: tuple[tuple[Expr, int], ...]
    principal: tuple[tuple[Occurrence, ...], ...]
    unknown: FunctionSymbol | None

    def of(self, symbol: FunctionSymbol) -> tuple[Occurrence, ...]:
        """The principal occurrences of `symbol`, over all monomials."""
        return tuple(o for found in self.principal for o in found if o.symbol == symbol)

    @property
    def kind(self) -> TraceKind | None:
        """The trace kind of the principal unknown, if all its occurrences agree."""
        if self.unknown is None:
            return None
        kinds = {o.kind for o in self.of(self.unknown)}
        return kinds.pop() if len(kinds) == 1 else None

    @property
    def order(self) -> int:
        """The highest order of the principal unknown."""
        if self.unknown is None:
            return 0
        return max(o.order for o in self.of(self.unknown))


def condition_traces(
    constraint: Constraint,
    unknowns: frozenset[FunctionSymbol],
    time: Variable | None,
    rank: Mapping[FunctionSymbol, int] | None = None,
) -> ConditionTraces:
    """The terms of a condition, their principal occurrences and its unknown.

    The principal unknown has the highest principal order. Among unknowns of equal
    order it is the one whose highest trace stands alone most often, in a monomial
    whose coefficient holds no other unknown: d₁∂ₙc₁ in ∂ₙ((d₁ + a c₂) c₁) makes
    that condition one on c₁, and D∂ₙρ in D∂ₙρ − χρ∂ₙc one on ρ. Remaining ties go
    to the unknown with the highest `rank`, then to the first one found.
    """
    terms = constraint.residual_terms()
    found = tuple(principal(term, unknowns, time) for term, _ in terms)  # type: ignore
    alone = _alone(constraint, unknowns, time)
    best: tuple[int, int, int, int] | None = None
    unknown = None
    position = 0
    for occurrences_ in found:
        for occurrence in occurrences_:
            symbol = occurrence.symbol
            key = (
                occurrence.order,
                alone.get((symbol, occurrence.order), 0),
                (rank or {}).get(symbol, 0),
                -position,
            )
            position += 1
            if best is None or key > best:
                best, unknown = key, symbol
    return ConditionTraces(terms, found, unknown)  # type: ignore


def _alone(
    constraint: Constraint, unknowns: frozenset[FunctionSymbol], time: Variable | None
) -> Counter:
    """How often each (unknown, order) is the only unknown of a monomial."""
    counted: Counter = Counter()
    try:
        monomials = expand(constraint.lhs, unknowns) + expand(constraint.rhs, unknowns)
    except ValueError as failure:
        _LOG.debug(
            "No monomials of %s (%s): the principal unknown is chosen without them.",
            constraint,
            failure,
        )
        return counted
    for monomial in monomials:
        if monomial.core is None:
            continue
        found = occurrences(monomial.core, unknowns, time)
        symbols = {o.symbol for o in found}
        if len(symbols) == 1:
            (symbol,) = symbols
            counted[(symbol, max(o.order for o in found))] += 1
    return counted


def _full(fixed: Mapping, order: int, components: int) -> bool:
    """Whether every trace of order `order` of a function with `components`
    components vanishes: its value, and then each normal derivative in turn (the
    tangential derivatives of a vanishing trace vanish too)."""
    if order == 0:
        total = sum(fixed.get((0, kind), 0) for kind in TraceKind)
        return total >= components
    here = fixed.get((order, TraceKind.FULL), 0) + fixed.get((order, TraceKind.NORMAL), 0)
    return here >= components and _full(fixed, order - 1, components)


def vector_count(components: int, dim: int) -> int:
    """How many vectors of length `dim` a value of `components` components holds
    (at least one)."""
    return max(1, components // max(dim, 1))


def vanishes(
    fixed: Mapping[tuple[int, TraceKind], int],
    order: int,
    kind: TraceKind,
    components: int,
    dim: int,
) -> bool:
    """Whether the trace (`order`, `kind`) of a test function vanishes.

    `fixed` counts the components of each (order, kind) of trace that essential
    conditions fix for the unknown the test function belongs to, which has
    `components` components on a domain of dimension `dim`. The normal trace of a
    vector field is one component, the tangential one d - 1.
    """
    if _full(fixed, order, components):
        return True
    vectors = vector_count(components, dim)
    if kind is TraceKind.NORMAL:
        if order == 0:
            return fixed.get((0, TraceKind.NORMAL), 0) >= vectors
        here = fixed.get((order, TraceKind.NORMAL), 0) + fixed.get(
            (order, TraceKind.FULL), 0
        )
        return here >= components
    if kind is TraceKind.TANGENTIAL and order == 0:
        return fixed.get((0, TraceKind.TANGENTIAL), 0) >= vectors * (dim - 1)
    return False


def conditions_traces(
    rows: tuple[Row, ...],
    unknowns: frozenset[FunctionSymbol],
    time: Variable | None,
    rank: Mapping[FunctionSymbol, int],
) -> dict[int, ConditionTraces]:
    """The traces of every row that is not a bulk equation, by constraint index.

    The principal unknown is chosen as in `condition_traces`, with `rank` (the rank
    of each unknown's function space) breaking ties, except for an initial
    condition: it belongs to the unknown of highest time order, whose value at the
    initial time it fixes.
    """
    found = {}
    for row in rows:
        if row.region is Region.BULK:
            continue
        traces = condition_traces(row.constraint, unknowns, time, rank)
        if row.region is Region.INITIAL and row.unknowns:
            orders = row.time_orders
            traces = replace(traces, unknown=max(orders, key=orders.__getitem__))
        found[row.constraint_index] = traces
    return found
