"""Function spaces, and a first guess of the space of each unknown.

A `FunctionSpace` is L² = H⁰, a Sobolev space Hᵏ, H(div) or H(curl). It says how many
derivatives a function in it has, which of its boundary traces are essential, and how
many boundary conditions per point it needs:

    space    essential traces                  conditions per point
    L2       none                              0
    Hᵏ       every trace of order < k          k per component
    H(div)   the normal trace u·n              1 per vector
    H(curl)  the tangential trace n×u          d - 1 per vector

The other traces are natural: they are stated by natural conditions, through the
boundary terms of the weak form.

The guess. Take a bulk equation whose highest spatial order over its unknowns is m.
Its weak form moves r = m // 2 derivatives onto the test function, so an unknown
differentiated k times needs max(0, k - r) derivatives in the space: 0 gives L2, 1
gives H(div) or H(curl) if every spatial operator applied to it is a div or a curl
(then the full gradient is not needed) and H1 otherwise, and j ≥ 2 gives Hʲ.

First-order systems (m = 1, so r = 0) get the dual mixed form: a scalar unknown that
only enters first-order equations as a gradient term ∇p (or c∇p), in a system where
another unknown enters as a divergence term, is in L2. Its gradient moves onto the test
function as the adjoint of that divergence: mixed Darcy has u in H(div) and p in L2.

The strongest space over all equations wins, in the order L2 < H(div), H(curl) < H1 <
H2 < ...; H(div) and H(curl) together give H1. Time derivatives are ignored. The weak
form (M8) decides what is really used.
"""

from __future__ import annotations

from typing import ClassVar

from qewton.config.variables import Variable
from qewton.equations.analysis.classification.facts import Fact
from qewton.equations.analysis.classification.rows import Region, Row
from qewton.equations.analysis.classification.traces import TraceKind
from qewton.equations.analysis.structure.structure import signed_terms
from qewton.equations.expr.apply import Apply
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.expr.ops import OPS, Operator
from qewton.equations.geometry.coordinates import coordinate_factors


class FunctionSpace:
    """L2 (`sobolev(0)`), Hᵏ (`sobolev(k)`), H(div) or H(curl).

    Spaces are unique objects, so `space is FunctionSpace.H1` works. `value` is the
    printed name.
    """

    L2: ClassVar[FunctionSpace]
    H1: ClassVar[FunctionSpace]
    H2: ClassVar[FunctionSpace]
    H_DIV: ClassVar[FunctionSpace]
    H_CURL: ClassVar[FunctionSpace]

    _cache: ClassVar[dict[tuple[str, int], FunctionSpace]] = {}
    __slots__ = ("kind", "order")

    kind: str
    order: int

    def __new__(cls, kind: str, order: int) -> FunctionSpace:
        if kind not in ("H", "div", "curl"):
            raise ValueError(f"Unknown kind of function space: {kind!r}.")
        if order < 0 or (kind != "H" and order != 1):
            raise ValueError(f"No function space {kind!r} of order {order}.")
        key = (kind, order)
        found = cls._cache.get(key)
        if found is None:
            found = super().__new__(cls)
            object.__setattr__(found, "kind", kind)
            object.__setattr__(found, "order", order)
            cls._cache[key] = found
        return found

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Function spaces are immutable.")

    def __reduce__(self):
        return (FunctionSpace, (self.kind, self.order))

    @classmethod
    def sobolev(cls, order: int) -> FunctionSpace:
        """Hᵏ; order 0 is L2."""
        return cls("H", order)

    @property
    def value(self) -> str:
        if self.kind == "div":
            return "H(div)"
        if self.kind == "curl":
            return "H(curl)"
        return "L2" if self.order == 0 else f"H{self.order}"

    def __repr__(self) -> str:
        return f"FunctionSpace.{self.value}"

    def __str__(self) -> str:
        return self.value

    @property
    def highest_order(self) -> int:
        """The highest spatial derivative order of a function in it: 1 for H1."""
        return self.order

    @property
    def rank(self) -> int:
        """Orders the spaces by strength: L2 < H(div), H(curl) < H1 < H2 < ..."""
        return 2 * self.order - (1 if self.kind != "H" else 0)

    def stronger(self, other: FunctionSpace) -> FunctionSpace:
        """The weaker of the spaces that are contained in both."""
        if {self.kind, other.kind} == {"div", "curl"}:
            return FunctionSpace.H1
        return self if self.rank >= other.rank else other

    def is_essential(self, order: int, kind: TraceKind) -> bool:
        """Whether a trace of this order and kind is essential for this space."""
        if self.kind == "div":
            return order == 0 and kind is not TraceKind.TANGENTIAL
        if self.kind == "curl":
            return order == 0 and kind is not TraceKind.NORMAL
        return order < self.order

    def conditions(self, components: int, dim: int) -> int:
        """How many boundary conditions per point a function of `components`
        components on a domain of dimension `dim` needs."""
        vectors = max(1, components // max(dim, 1))
        if self.kind == "div":
            return vectors
        if self.kind == "curl":
            return vectors * (dim - 1)
        return self.order * components


FunctionSpace.L2 = FunctionSpace.sobolev(0)
FunctionSpace.H1 = FunctionSpace.sobolev(1)
FunctionSpace.H2 = FunctionSpace.sobolev(2)
FunctionSpace.H_DIV = FunctionSpace("div", 1)
FunctionSpace.H_CURL = FunctionSpace("curl", 1)


def highest_order(space: FunctionSpace) -> int:
    """The highest spatial derivative order a function in `space` has: 1 for H1."""
    return space.highest_order


_BY_OPERATOR = {OPS.div: FunctionSpace.H_DIV, OPS.curl: FunctionSpace.H_CURL}


def _operators(
    expr: Expr, symbol: FunctionSymbol, time: Variable | None
) -> set[Operator]:
    """The spatial derivative operators applied directly to `symbol` in `expr`."""
    found: set[Operator] = set()
    for child in expr.children():
        if isinstance(expr, Apply) and expr.op.takes_axes and child == symbol:
            axes = coordinate_factors(expr.axes)  # type: ignore
            if any(axis != time for axis in axes):
                found.add(expr.op)
        found |= _operators(child, symbol, time)
    return found


def _needed(
    row: Row, symbol: FunctionSymbol, time: Variable | None, r: int
) -> FunctionSpace:
    order = max(0, row.space_order(symbol, time) - r)
    if order != 1:
        return FunctionSpace.sobolev(order)
    operators: set[Operator] = set()
    for side in row.constraint.sides:
        operators |= _operators(side, symbol, time)
    if len(operators) == 1:
        return _BY_OPERATOR.get(operators.pop(), FunctionSpace.H1)
    return FunctionSpace.H1


def _top_order(row: Row, time: Variable | None) -> int:
    return max((row.space_order(s, time) for s in row.orders), default=0)


def _gradient_term(term: Expr, symbol: FunctionSymbol) -> bool:
    """Whether `term` is ∇p or c∇p for a scalar factor c without p."""
    if isinstance(term, Apply) and term.op is OPS.mul:
        first, second = term.args
        for factor, rest in ((first, second), (second, first)):
            if not factor.contains((symbol,)) and factor.shape == ():  # type: ignore
                return _gradient_term(rest, symbol)  # type: ignore
        return False
    return isinstance(term, Apply) and term.op is OPS.grad and term.args[0] == symbol


def _divergence_term(term: Expr, unknowns: frozenset) -> bool:
    if isinstance(term, Apply) and term.op is OPS.mul:
        return any(_divergence_term(a, unknowns) for a in term.args)  # type: ignore
    return isinstance(term, Apply) and term.op is OPS.div and term.args[0] in unknowns


def _dual_mixed(rows: list[Row], time: Variable | None) -> set[FunctionSymbol]:
    """The scalar unknowns that only enter first-order equations as gradient terms,
    in a system with a divergence term of another unknown (see the module text)."""
    first_order = [r for r in rows if _top_order(r, time) == 1]
    unknowns = frozenset(s for r in first_order for s in r.orders)
    has_divergence = any(
        _divergence_term(term, unknowns)
        for r in first_order
        for side in r.constraint.sides
        for term, _ in signed_terms(side)
    )
    if not has_divergence:
        return set()
    found = set()
    for symbol in unknowns:
        if symbol.shape != () or any(
            symbol in r.orders and _top_order(r, time) != 1 for r in rows
        ):
            continue
        terms = [
            term
            for r in first_order
            if symbol in r.orders
            for side in r.constraint.sides
            for term, _ in signed_terms(side)
            if term.contains((symbol,))  # type: ignore
        ]
        if terms and all(_gradient_term(t, symbol) for t in terms):  # type: ignore
            found.add(symbol)
    return found


def function_spaces(rows: tuple[Row, ...], time: Variable | None) -> tuple[Fact, ...]:
    """One fact per unknown that occurs in a bulk equation."""
    bulk = [row for row in rows if row.region is Region.BULK]
    mixed = _dual_mixed(bulk, time)
    spaces: dict[FunctionSymbol, FunctionSpace] = {}
    where: dict[FunctionSymbol, list[int]] = {}
    for row in bulk:
        top = _top_order(row, time)
        for symbol in row.orders:
            if symbol in mixed:
                need = FunctionSpace.L2
            else:
                need = _needed(row, symbol, time, top // 2)
            spaces[symbol] = spaces.get(symbol, FunctionSpace.L2).stronger(need)
            where.setdefault(symbol, []).append(row.index)
    return tuple(
        Fact(
            "function_space",
            symbol,
            space,
            "derivatives left after moving half the equation order to the test function"
            + (", in the dual mixed form" if symbol in mixed else ""),
            tuple(where[symbol]),
        )
        for symbol, space in spaces.items()
    )
