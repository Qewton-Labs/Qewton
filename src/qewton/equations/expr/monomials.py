"""Expressions as sums of monomials, to compare terms however they are written.

    expand(expr, keep) -> tuple[Monomial, ...]

Each monomial is `coef · f₁ ⋯ f_k · core`:

- `coef` is a number;
- the factors are scalar sub-expressions without a symbol of `keep`: coefficients
  and data such as ν, k(x) or h, in a fixed order;
- the core is the rest, which holds the symbols of `keep`, normals and the
  non-scalar data, or None for 1.

Sums and differences are expanded. Products, `dot`, `inner` and `cross` are expanded
in both arguments, and the linear operators (`transpose`, `tr`, components and the
derivatives) term by term. A scalar factor leaves a product, `dot`, `inner`, `cross`
and the linear operators, and a derivative only if it is constant along the
derivative's axes: ∇(ν u) = ν ∇u for a constant ν, but ∇(k(x) u) stays whole.
Restrictions to sets of lower dimension (a boundary, a part of one, an interface,
Γ × I) are dropped, because the monomials are compared inside one integral over one
such set, where every trace onto it is the identity. A restriction to a subdomain is
kept: it selects one side of an interface, and the traces of u from the two sides of
an interface differ. Other nodes
(sin, powers, integrals, shifts) are kept whole, with their children rewritten in the
same form. Monomials with the same factors and core are added, and zero ones dropped.

The unit vectors of one boundary are orthonormal: n·n = τ·τ = 1 and n·τ = 0, and the
tangential part of s n vanishes, so (p n)·n = p, (p n)·τ = 0 and
tangential(ν∂ₙu − p n, n) = ν tangential(∂ₙu, n).

So ν ∂ₙu|_Γ, (ν∇u)|_{Γ×I}·n and ∇u·(ν n) all give the monomial 1 · ν · (∇u·n).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from math import isclose

from qewton.equations.expr.apply import Apply
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import (
    Const,
    FrameVector,
    FunctionSymbol,
    Normal,
    Tangent,
)
from qewton.equations.expr.ops import OPS, Shape, ShapeError
from qewton.equations.expr.wrappers import Index, Restrict
from qewton.equations.geometry.coordinates import coordinate_factors

_BILINEAR = (OPS.mul, OPS.dot, OPS.inner, OPS.cross)
_LINEAR = (OPS.transpose, OPS.tr)
_TOLERANCE = 1e-12


@dataclass(frozen=True)
class Monomial:
    """`coef · factors · core`; a core of None stands for 1."""

    coef: float
    factors: tuple[Expr, ...]
    core: Expr | None

    @property
    def key(self) -> tuple[tuple[Expr, ...], Expr | None]:
        """What two monomials share when they differ only by their coefficient."""
        return (self.factors, self.core)

    def scaled(self, value: float) -> Monomial:
        return replace(self, coef=self.coef * value)

    def magnitude(self) -> Expr | None:
        """`|coef| · factors · core` as an expression, None for the number 1."""
        parts: list[Expr] = []
        if not isclose(abs(self.coef), 1.0):
            parts.append(Const(abs(self.coef)))
        parts.extend(self.factors)
        if self.core is not None:
            parts.append(self.core)
        if not parts:
            return None
        result = parts[0]
        for part in parts[1:]:
            result = OPS.mul(result, part)
        return result

    def to_expr(self) -> Expr:
        """The monomial as an expression, with its sign."""
        body = self.magnitude() or Const(1.0)
        return OPS.neg(body) if self.coef < 0 else body


def to_expr(monomials: Iterable[Monomial]) -> Expr:
    """The sum of `monomials` as an expression; 0 for none."""
    result: Expr | None = None
    for monomial in monomials:
        body = monomial.magnitude() or Const(1.0)
        if result is None:
            result = monomial.to_expr()
        elif monomial.coef < 0:
            result = OPS.sub(result, body)
        else:
            result = OPS.add(result, body)
    return Const(0.0) if result is None else result


def _sort_key(expr: Expr) -> tuple[str, str]:
    return (str(expr), type(expr).__name__)


def combine(monomials: Iterable[Monomial]) -> tuple[Monomial, ...]:
    """Add the monomials with the same factors and core, and drop the zero ones."""
    total: dict[tuple, Monomial] = {}
    for monomial in monomials:
        seen = total.get(monomial.key)
        total[monomial.key] = (
            monomial if seen is None else replace(seen, coef=seen.coef + monomial.coef)
        )
    return tuple(m for m in total.values() if abs(m.coef) > _TOLERANCE)


class _Expander:
    """The rules of `expand`, for one set of kept symbols and shapes."""

    def __init__(
        self,
        keep: frozenset[FunctionSymbol],
        shapes: Mapping[FunctionSymbol, Shape] | None,
    ) -> None:
        self.keep = keep
        self.shapes = shapes or {}
        self.rules = {
            OPS.neg: self._negated,
            OPS.add: self._sum,
            OPS.sub: self._sum,
            OPS.tangential: self._tangential,
            **dict.fromkeys(_BILINEAR, self._bilinear),
            **dict.fromkeys(_LINEAR, self._linear),
        }

    def shape(self, expr: Expr) -> Shape | None:
        try:
            return expr.shape_with(self.shapes)
        except ShapeError:
            return None

    def settle(self, coef: float, factors: list[Expr], core: Expr | None) -> Monomial:
        """A monomial whose core, if scalar and free of kept symbols, is a factor."""
        if core is not None and self._is_factor(core):
            factors = factors + [core]
            core = None
        return Monomial(coef, tuple(sorted(factors, key=_sort_key)), core)

    def _is_factor(self, expr: Expr) -> bool:
        return (
            not expr.contains(self.keep)
            and not any(isinstance(n, FrameVector) for n in expr.walk())
            and self.shape(expr) == ()
        )

    def leaf(self, expr: Expr) -> tuple[Monomial, ...]:
        if isinstance(expr, Const):
            return self._const(expr)
        return (self.settle(1.0, [], expr),)

    def _const(self, expr: Const) -> tuple[Monomial, ...]:
        value = expr.value
        if isinstance(value, (int, float)):
            return () if value == 0 else (Monomial(float(value), (), None),)
        if _all_zero(value):
            return ()
        return (Monomial(1.0, (), expr),)

    def expand(self, expr: Expr) -> tuple[Monomial, ...]:
        if isinstance(expr, Restrict):
            if expr.on.codim > 0:
                return self.expand(expr.expr)
            return self.leaf(self._canonical_children(expr))
        if isinstance(expr, Index):
            return self._termwise(expr.expr, lambda core: Index(core, expr.index))
        if isinstance(expr, Apply):
            return self._apply(expr)
        return self.leaf(self._canonical_children(expr))

    def _apply(self, expr: Apply) -> tuple[Monomial, ...]:
        rule = self.rules.get(expr.op)
        if rule is not None:
            return rule(expr)
        if expr.op.takes_axes:
            return self._derivative(expr)
        return self.leaf(self._canonical_children(expr))

    def _negated(self, expr: Apply) -> tuple[Monomial, ...]:
        return tuple(m.scaled(-1.0) for m in self.expand(expr.args[0]))  # type: ignore

    def _sum(self, expr: Apply) -> tuple[Monomial, ...]:
        first, second = (self.expand(a) for a in expr.args[:2])  # type: ignore
        sign = -1.0 if expr.op is OPS.sub else 1.0
        return first + tuple(m.scaled(sign) for m in second)

    def _tangential(self, expr: Apply) -> tuple[Monomial, ...]:
        """tangential(v, n) term by term: s n has none, s τ is its own."""
        vector, normal = expr.args[:2]
        found = []
        for m in self.expand(vector):  # type: ignore
            if m.core is None:
                continue
            _, frame = _frame(m.core)
            if isinstance(frame, Normal) and frame.of == normal.of:  # type: ignore
                continue
            if isinstance(frame, Tangent) and frame.of == normal.of:  # type: ignore
                found.append(m)
            else:
                found.append(
                    self.settle(m.coef, list(m.factors), OPS.tangential(m.core, normal))
                )
        return tuple(found)

    def _linear(self, expr: Apply) -> tuple[Monomial, ...]:
        return self._termwise(expr.args[0], expr.op)  # type: ignore

    def _termwise(self, operand: Expr, build) -> tuple[Monomial, ...]:
        """A linear map applied to each monomial of `operand`; numbers drop out."""
        return tuple(
            self.settle(m.coef, list(m.factors), build(m.core))
            for m in self.expand(operand)
            if m.core is not None
        )

    def _canonical_children(self, expr: Expr) -> Expr:
        children = expr.children()
        if not children:
            return expr
        return expr.with_children(
            tuple(to_expr(combine(self.expand(c))) for c in children)
        )

    def _bilinear(self, expr: Apply) -> tuple[Monomial, ...]:
        first, second = (self.expand(a) for a in expr.args[:2])  # type: ignore
        found = []
        for a in first:
            for b in second:
                core = self._product(expr.op, a.core, b.core)
                if core is _ZERO:
                    continue
                found.append(self.settle(a.coef * b.coef, [*a.factors, *b.factors], core))
        return tuple(found)

    def _product(self, op, a: Expr | None, b: Expr | None) -> Expr | None:
        if a is None or b is None:
            if op in (OPS.mul, OPS.inner):
                return b if a is None else a
            return _ZERO  # dot or cross with a number cannot occur
        if op in (OPS.dot, OPS.inner):
            framed = _frame_product(a, b)
            if framed is not _NOT_FRAMED:
                return framed
        if op in (OPS.mul, OPS.inner) and self.shape(a) == () == self.shape(b):
            a, b = sorted((a, b), key=_sort_key)
        return op(a, b)

    def _derivative(self, expr: Apply) -> tuple[Monomial, ...]:
        operand, axes = expr.args[0], expr.args[expr.op.arity]
        along = set(coordinate_factors(axes))  # type: ignore
        found = []
        for m in self.expand(operand):  # type: ignore
            outside = [f for f in m.factors if not f.free_axes & along]
            inside = [f for f in m.factors if f.free_axes & along]
            parts = inside + ([m.core] if m.core is not None else [])
            if not parts:
                continue  # the derivative of a constant
            body = parts[0]
            for part in parts[1:]:
                body = OPS.mul(body, part)
            found.append(self.settle(m.coef, outside, expr.op(body, axes)))
        return tuple(found)


class _Zero:
    """Marks a product that vanishes."""


_ZERO = _Zero()
_NOT_FRAMED = object()


def _frame(core: Expr) -> tuple[Expr | None, FrameVector | None]:
    """(s, F) for a core F or s·F with a normal or tangent F; (None, None) else."""
    if isinstance(core, FrameVector):
        return None, core
    if isinstance(core, Apply) and core.op is OPS.mul:
        first, second = core.args
        if isinstance(second, FrameVector) and not isinstance(first, FrameVector):
            return first, second  # type: ignore
        if isinstance(first, FrameVector) and not isinstance(second, FrameVector):
            return second, first  # type: ignore
    return None, None


def _frame_product(a: Expr, b: Expr):
    """a·b for a = s F and b = r G with unit vectors F, G of one boundary: s r if
    F and G are both normals or both tangents, 0 for a normal and a tangent."""
    s, first = _frame(a)
    r, second = _frame(b)
    if first is None or second is None or first.of != second.of:
        return _NOT_FRAMED
    if type(first) is not type(second):
        return _ZERO
    if s is None or r is None:
        return r if s is None else s
    return OPS.mul(s, r)


def _all_zero(value: object) -> bool:
    if isinstance(value, tuple):
        return all(_all_zero(v) for v in value)
    return value == 0


def expand(
    expr: Expr,
    keep: Collection[FunctionSymbol],
    shapes: Mapping[FunctionSymbol, Shape] | None = None,
) -> tuple[Monomial, ...]:
    """`expr` as combined monomials; see the module docstring.

    `keep` holds the symbols that stay in the core (the unknowns and test functions),
    and `shapes` the shapes of symbols whose shape is not declared.
    """
    return combine(_Expander(frozenset(keep), shapes).expand(expr))
