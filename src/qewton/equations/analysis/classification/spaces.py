"""Function spaces, and a first guess of the space of each unknown.

A `FunctionSpace` is L² = H⁰ or a Sobolev space Hᵏ (`Sobolev`), H(div) (`HDiv`) or
H(curl) (`HCurl`). Each says how many derivatives a function in it has, which of its
boundary traces are essential, and how many boundary conditions per point it needs:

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
H2 < ...; H(div) and H(curl) together give H1. Time derivatives are ignored. An
unknown in no bulk equation is taken to be in H1 (`SpaceGuesses.of`).
`compile.weak_form` decides the spaces that are used (`WeakProblem.spaces`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar

from qewton.config.variables import Variable
from qewton.equations.analysis.classification.findings import Finding
from qewton.equations.analysis.classification.rows import Region, Row
from qewton.equations.analysis.classification.traces import TraceKind, vector_count
from qewton.equations.expr import Apply, Expr, FunctionSymbol, OPS, Operator


class FunctionSpace(ABC):
    """A function space of the weak form: `Sobolev(k)` (L2 for k = 0), `HDiv()` or
    `HCurl()`; see the module docstring.

    `order` is the number of derivatives a function in it has. Spaces are unique
    objects, so `space is FunctionSpace.H1` works, and immutable. `value` is the
    printed name.
    """

    L2: ClassVar[FunctionSpace]
    H1: ClassVar[FunctionSpace]
    H2: ClassVar[FunctionSpace]
    H_DIV: ClassVar[FunctionSpace]
    H_CURL: ClassVar[FunctionSpace]

    _instances: ClassVar[dict[tuple[type, int], FunctionSpace]] = {}
    __slots__ = ("order",)

    order: int

    @classmethod
    def _unique(cls, order: int) -> FunctionSpace:
        """The one space of this class with derivative order `order`."""
        key = (cls, order)
        found = FunctionSpace._instances.get(key)
        if found is None:
            found = object.__new__(cls)
            object.__setattr__(found, "order", order)
            FunctionSpace._instances[key] = found
        return found

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Function spaces are immutable.")

    @property
    @abstractmethod
    def value(self) -> str:
        """The printed name: L2, H1, H2, ..., H(div) or H(curl)."""

    @property
    @abstractmethod
    def rank(self) -> int:
        """Orders the spaces by strength: L2 < H(div), H(curl) < H1 < H2 < ..."""

    @property
    def full_traces(self) -> bool:
        """Whether every component of a function in it has a trace on the boundary,
        as in Hᵏ for k ≥ 1; L2 has none, H(div) and H(curl) only part of one."""
        return False

    @abstractmethod
    def is_essential(self, order: int, kind: TraceKind) -> bool:
        """Whether a trace of derivative order `order` and kind `kind` is essential
        for this space, so a condition stating it is imposed on the space."""

    @abstractmethod
    def conditions(self, components: int, dim: int) -> int:
        """How many boundary conditions per point a function of `components`
        components on a domain of dimension `dim` needs."""

    def for_order(self, order: int) -> FunctionSpace:
        """The space for a function differentiated `order` times in a weak form that
        started from this guess: this space if it has that order, else Hᵏ for
        k = `order`."""
        return self if order == self.order else Sobolev(order)

    def stronger(self, other: FunctionSpace) -> FunctionSpace:
        """The higher-ranked of the two spaces (see `rank`); two different spaces of
        the same rank, H(div) and H(curl), give the Sobolev space of their order, H1,
        the weakest space contained in both."""
        if self.rank == other.rank and self is not other:
            return Sobolev(self.order)
        return self if self.rank >= other.rank else other

    def __repr__(self) -> str:
        return f"FunctionSpace.{self.value}"

    def __str__(self) -> str:
        return self.value


class Sobolev(FunctionSpace):
    """Hᵏ, the functions with k derivatives; L2 for k = 0. Every trace of order
    below k is essential, and a function needs k conditions per component."""

    __slots__ = ()

    def __new__(cls, order: int) -> Sobolev:
        if not isinstance(order, int) or order < 0:
            raise ValueError(
                f"A Sobolev space has a non-negative integer order, got {order!r}."
            )
        return cls._unique(order)  # type: ignore[return-value]

    def __reduce__(self):
        return (Sobolev, (self.order,))

    @property
    def value(self) -> str:
        return f"H{self.order}" if self.order else "L2"

    @property
    def rank(self) -> int:
        return 2 * self.order

    @property
    def full_traces(self) -> bool:
        return self.order > 0

    def is_essential(self, order: int, kind: TraceKind) -> bool:
        return order < self.order

    def conditions(self, components: int, dim: int) -> int:
        return self.order * components


class HDiv(FunctionSpace):
    """H(div), the vector fields with a divergence. The normal trace u·n is
    essential; a function needs one condition per vector."""

    __slots__ = ()

    def __new__(cls) -> HDiv:
        return cls._unique(1)  # type: ignore[return-value]

    def __reduce__(self):
        return (HDiv, ())

    @property
    def value(self) -> str:
        return "H(div)"

    @property
    def rank(self) -> int:
        return 1

    def is_essential(self, order: int, kind: TraceKind) -> bool:
        return order == 0 and kind is not TraceKind.TANGENTIAL

    def conditions(self, components: int, dim: int) -> int:
        return vector_count(components, dim)


class HCurl(FunctionSpace):
    """H(curl), the vector fields with a curl. The tangential trace n×u is
    essential; a function needs d - 1 conditions per vector."""

    __slots__ = ()

    def __new__(cls) -> HCurl:
        return cls._unique(1)  # type: ignore[return-value]

    def __reduce__(self):
        return (HCurl, ())

    @property
    def value(self) -> str:
        return "H(curl)"

    @property
    def rank(self) -> int:
        return 1

    def is_essential(self, order: int, kind: TraceKind) -> bool:
        return order == 0 and kind is not TraceKind.NORMAL

    def conditions(self, components: int, dim: int) -> int:
        return vector_count(components, dim) * (dim - 1)


FunctionSpace.L2 = Sobolev(0)
FunctionSpace.H1 = Sobolev(1)
FunctionSpace.H2 = Sobolev(2)
FunctionSpace.H_DIV = HDiv()
FunctionSpace.H_CURL = HCurl()


_BY_OPERATOR = {OPS.div: FunctionSpace.H_DIV, OPS.curl: FunctionSpace.H_CURL}


def _operators(
    expr: Expr, symbol: FunctionSymbol, time: Variable | None
) -> set[Operator]:
    """The spatial derivative operators applied directly to `symbol` in `expr`."""
    found: set[Operator] = set()
    step = expr.differentiation()
    if isinstance(expr, Apply) and step is not None and step.spatial(time):
        if symbol in expr.operands:
            found.add(expr.op)
    for child in expr.children():
        found |= _operators(child, symbol, time)
    return found


def _needed(
    row: Row, symbol: FunctionSymbol, time: Variable | None, r: int
) -> FunctionSpace:
    order = max(0, row.space_order(symbol) - r)
    if order != 1:
        return Sobolev(order)
    operators: set[Operator] = set()
    for side in row.constraint.sides:
        operators |= _operators(side, symbol, time)
    if len(operators) == 1:
        return _BY_OPERATOR.get(operators.pop(), FunctionSpace.H1)
    return FunctionSpace.H1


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


def _dual_mixed(rows: list[Row]) -> set[FunctionSymbol]:
    """The scalar unknowns that only enter first-order equations as gradient terms,
    in a system with a divergence term of another unknown (see the module text)."""
    first_order = [r for r in rows if r.top_space_order == 1]
    unknowns = frozenset(s for r in first_order for s in r.unknowns)
    has_divergence = any(
        _divergence_term(term, unknowns)
        for r in first_order
        for side in r.constraint.sides
        for term, _ in side.signed_terms()
    )
    if not has_divergence:
        return set()
    found = set()
    for symbol in unknowns:
        if symbol.shape != () or any(
            symbol in r.unknowns and r.top_space_order != 1 for r in rows
        ):
            continue
        terms = [
            term
            for r in first_order
            if symbol in r.unknowns
            for side in r.constraint.sides
            for term, _ in side.signed_terms()
            if term.contains((symbol,))  # type: ignore
        ]
        if terms and all(_gradient_term(t, symbol) for t in terms):  # type: ignore
            found.add(symbol)
    return found


@dataclass(frozen=True)
class SpaceGuess(Finding):
    """The first-guess function space of the unknown `symbol`, read from the bulk
    equations with the indices `constraint_indices`."""

    symbol: FunctionSymbol
    space: FunctionSpace
    why: str
    constraint_indices: tuple[int, ...] = ()

    @property
    def subject(self) -> FunctionSymbol:
        return self.symbol

    @property
    def value(self) -> FunctionSpace:
        return self.space


@dataclass(frozen=True)
class SpaceGuesses:
    """The first-guess space of each unknown in a bulk equation, one `SpaceGuess`
    each; iterating gives the guesses."""

    DEFAULT: ClassVar[FunctionSpace] = FunctionSpace.H1

    guesses: tuple[SpaceGuess, ...]

    def of(self, symbol: FunctionSymbol) -> FunctionSpace:
        """The space of `symbol`; `DEFAULT`, H1, for an unknown in no bulk
        equation."""
        return next((g.space for g in self.guesses if g.symbol == symbol), self.DEFAULT)

    @property
    def by_unknown(self) -> dict[FunctionSymbol, FunctionSpace]:
        """The guessed space of each unknown in a bulk equation."""
        return {g.symbol: g.space for g in self.guesses}

    def __iter__(self) -> Iterator[SpaceGuess]:
        return iter(self.guesses)

    def __len__(self) -> int:
        return len(self.guesses)


def function_spaces(rows: tuple[Row, ...], time: Variable | None) -> SpaceGuesses:
    """The first-guess space of each unknown that occurs in a bulk equation; `time`
    is the time coordinate or None."""
    bulk = [row for row in rows if row.region is Region.BULK]
    mixed = _dual_mixed(bulk)
    spaces: dict[FunctionSymbol, FunctionSpace] = {}
    where: dict[FunctionSymbol, list[int]] = {}
    for row in bulk:
        for symbol in row.unknowns:
            if symbol in mixed:
                need = FunctionSpace.L2
            else:
                need = _needed(row, symbol, time, row.top_space_order // 2)
            spaces[symbol] = spaces.get(symbol, FunctionSpace.L2).stronger(need)
            where.setdefault(symbol, []).append(row.constraint_index)
    return SpaceGuesses(
        tuple(
            SpaceGuess(
                symbol,
                space,
                "derivatives left after moving half the equation order to the test "
                "function" + (", in the dual mixed form" if symbol in mixed else ""),
                tuple(where[symbol]),
            )
            for symbol, space in spaces.items()
        )
    )
