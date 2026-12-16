"""Expressions as sums of monomials, to compare terms however they are written.

    expand(expr, keep) -> tuple[Monomial, ...]

Each monomial is `coef · f₁ ⋯ f_k · core`:

- `coef` is a number;
- the factors are scalar sub-expressions without a symbol of `keep`: coefficients
  and data such as ν, k(x) or h, in a fixed order;
- the core is the rest, which holds the symbols of `keep`, normals and the
  non-scalar data, or None for 1.

Sums and differences are expanded. Multilinear operators (products, `dot`, `inner`,
`cross`) are expanded in both arguments, and the linear operators (`transpose`, `tr`,
components and the derivatives) term by term. A scalar factor leaves a multilinear
operator and a linear one, and a derivative only if it is constant along the
derivative's coordinates: ∇(ν u) = ν ∇u for a constant ν, but ∇(k(x) u) stays whole.
Restrictions to sets of lower dimension (a boundary, a part of one, an interface,
Γ × I) are dropped, because the monomials are compared inside one integral over one
such set, where every trace onto it is the identity. A restriction to a subdomain is
kept: it selects one side of an interface, and the traces of u from the two sides of
an interface differ. Other nodes (sin, powers, integrals, shifts) are kept whole,
with their children rewritten in the same form. Monomials with the same factors and
core are added, and zero ones dropped.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from functools import reduce, singledispatchmethod
from math import isclose
from typing import ClassVar

from qewton.equations.expr.apply import Apply
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import Const, FrameVector, FunctionSymbol
from qewton.equations.expr.linearity import OpLinearity
from qewton.equations.expr.ops import OPS
from qewton.equations.expr.shapes import ShapeError
from qewton.equations.expr.wrappers import Index, Restrict
from qewton.equations.geometry import Shape


@dataclass(frozen=True)
class Monomial:
    """`coef · factors · core`; a core of None stands for 1.

    Coefficients below `TOLERANCE` in magnitude count as zero, and ratios of
    coefficients that agree within `RELATIVE_TOLERANCE` as equal.
    """

    TOLERANCE: ClassVar[float] = 1e-12
    RELATIVE_TOLERANCE: ClassVar[float] = 1e-9

    coef: float
    factors: tuple[Expr, ...]
    core: Expr | None

    @property
    def key(self) -> tuple[frozenset[tuple[Expr, int]], Expr | None]:
        """What two monomials share when they differ only by their coefficient: the
        factors, in any order, and the core."""
        return (frozenset(Counter(self.factors).items()), self.core)

    def scaled(self, value: float) -> Monomial:
        """The monomial with its coefficient multiplied by `value`."""
        return replace(self, coef=self.coef * value)

    def magnitude(self) -> Expr | None:
        """`|coef| · factors · core` as an expression, None for the number 1."""
        parts: list[Expr] = []
        if not isclose(abs(self.coef), 1.0):
            parts.append(Const(abs(self.coef)))
        parts.extend(self.factors)
        if self.core is not None:
            parts.append(self.core)
        return reduce(OPS.mul, parts) if parts else None

    def to_expr(self) -> Expr:
        """The monomial as an expression, with its sign."""
        body = self.magnitude() or Const(1.0)
        return OPS.neg(body) if self.coef < 0 else body

    @staticmethod
    def sum(monomials: Iterable[Monomial]) -> Expr:
        """The sum of `monomials` as an expression, negative ones subtracted; 0 for
        none."""
        result: Expr | None = None
        for monomial in monomials:
            if result is None:
                result = monomial.to_expr()
            elif monomial.coef < 0:
                result = OPS.sub(result, monomial.scaled(-1.0).to_expr())
            else:
                result = OPS.add(result, monomial.to_expr())
        return Const(0.0) if result is None else result

    @classmethod
    def combine(cls, monomials: Iterable[Monomial]) -> tuple[Monomial, ...]:
        """Add the monomials with the same factors and core, and drop the zero ones."""
        total: dict[tuple, Monomial] = {}
        for monomial in monomials:
            seen = total.get(monomial.key)
            total[monomial.key] = (
                monomial
                if seen is None
                else replace(seen, coef=seen.coef + monomial.coef)
            )
        return tuple(m for m in total.values() if abs(m.coef) > cls.TOLERANCE)

    @classmethod
    def proportional(cls, first: Iterable[Monomial], second: Iterable[Monomial]) -> bool:
        """Whether two combined sums of monomials are nonzero multiples of each
        other."""
        first, second = tuple(first), tuple(second)
        if not first or len(first) != len(second):
            return False
        by_key = {m.key: m.coef for m in second}
        if set(by_key) != {m.key for m in first}:
            return False
        ratios = [m.coef / by_key[m.key] for m in first]
        return all(
            isclose(r, ratios[0], rel_tol=cls.RELATIVE_TOLERANCE, abs_tol=cls.TOLERANCE)
            for r in ratios
        )


@dataclass(frozen=True)
class MonomialRatio:
    """A scalar k = value · numerator / denominator between two monomials with the
    same core, such as ν/2 between ν∂ₙu and 2∂ₙu."""

    value: float
    numerator: tuple[Expr, ...]
    denominator: tuple[Expr, ...]

    @classmethod
    def between(cls, target: Monomial, source: Monomial) -> MonomialRatio:
        """k with target = k · source; their cores must agree."""
        top, bottom = Counter(target.factors), Counter(source.factors)
        return cls(
            target.coef / source.coef,
            tuple(sorted((top - bottom).elements(), key=_display_order)),
            tuple(sorted((bottom - top).elements(), key=_display_order)),
        )

    def same(self, other: MonomialRatio) -> bool:
        """Whether two ratios are equal: the same number and the same factors."""
        return (
            isclose(
                self.value,
                other.value,
                rel_tol=Monomial.RELATIVE_TOLERANCE,
                abs_tol=Monomial.TOLERANCE,
            )
            and self.numerator == other.numerator
            and self.denominator == other.denominator
        )

    def apply(self, monomial: Monomial) -> tuple[Monomial, tuple[Expr, ...]]:
        """k · monomial, with the factors of k first, and the factors k divides by
        that do not cancel against factors of `monomial`."""
        cancelled = Counter(monomial.factors) & Counter(self.denominator)
        left = Counter(self.denominator) - cancelled
        rest = []
        for factor in monomial.factors:
            if cancelled[factor] > 0:
                cancelled[factor] -= 1
            else:
                rest.append(factor)
        result = Monomial(
            self.value * monomial.coef, self.numerator + tuple(rest), monomial.core
        )
        return result, tuple(left.elements())

    def magnitude_times(self, body: Expr) -> Expr:
        """|k| · body: |value| and the numerator in front, divided by the
        denominator."""
        parts: list[Expr] = list(self.numerator)
        magnitude = abs(self.value)
        if not isclose(magnitude, 1.0, abs_tol=Monomial.TOLERANCE):
            parts.insert(0, Const(magnitude))
        for factor in reversed(parts):
            body = factor * body
        return self.divided(body, self.denominator)

    @staticmethod
    def divided(body: Expr, denominator: Iterable[Expr]) -> Expr:
        """`body` divided by each factor of `denominator`."""
        for factor in denominator:
            body = body * OPS.pow(factor, Const(-1))
        return body

    def __str__(self) -> str:
        times = " · ".join(str(f) for f in self.numerator) or "1"
        if self.denominator:
            times += " / (" + " · ".join(str(f) for f in self.denominator) + ")"
        return times


def _display_order(expr: Expr) -> tuple[str, str]:
    """The key that puts factors in a fixed order for display."""
    return (str(expr), type(expr).__name__)


def _frame(core: Expr) -> tuple[Expr | None, FrameVector | None]:
    """(s, F) for a core F or s·F with a normal or tangent F; (None, None) else."""
    if isinstance(core, FrameVector):
        return None, core
    if isinstance(core, Apply) and core.op is OPS.mul:
        first, second = core.operands
        if isinstance(second, FrameVector) and not isinstance(first, FrameVector):
            return first, second
        if isinstance(first, FrameVector) and not isinstance(second, FrameVector):
            return second, first
    return None, None


def _contract_frames(a: Expr, b: Expr) -> tuple[float, Expr | None] | None:
    """For a = s F and b = r G with unit vectors F, G of one set: the scalar product
    F·G and the core s r of what remains (None for 1); None if a and b are not of
    that form."""
    s, first = _frame(a)
    r, second = _frame(b)
    if first is None or second is None:
        return None
    value = first.dot(second)
    if value is None:
        return None
    if s is None or r is None:
        return value, r if s is None else s
    return value, OPS.mul(s, r)


class MonomialExpansion:
    """The expansion of expressions into monomials, for one set of kept symbols
    `keep` and the shapes `shapes` of symbols whose shape is not declared; see the
    module docstring for the rules."""

    def __init__(
        self,
        keep: frozenset[FunctionSymbol],
        shapes: Mapping[FunctionSymbol, Shape] | None = None,
    ) -> None:
        self.keep = keep
        self.shapes = shapes or {}
        self.rules = (
            (lambda op: op is OPS.tangential, self._tangential),
            (lambda op: op.differentiates, self._derivative),
            (lambda op: op.linearity is OpLinearity.MULTILINEAR, self._multilinear),
            (
                lambda op: op.linearity is OpLinearity.LINEAR and op.arity == 1,
                self._linear,
            ),
        )

    def shape(self, expr: Expr) -> Shape | None:
        """The shape of `expr`, with the given shapes of undeclared symbols."""
        return expr.shape_with(self.shapes)

    def settle(self, coef: float, factors: list[Expr], core: Expr | None) -> Monomial:
        """A monomial whose core, if scalar and free of kept symbols, is a factor."""
        if core is not None and self._is_factor(core):
            factors = factors + [core]
            core = None
        return Monomial(coef, tuple(sorted(factors, key=_display_order)), core)

    def _is_factor(self, expr: Expr) -> bool:
        return (
            not expr.contains(self.keep)
            and not any(isinstance(n, FrameVector) for n in expr.walk())
            and self.shape(expr) == ()
        )

    def leaf(self, expr: Expr) -> tuple[Monomial, ...]:
        """`expr` as a single monomial: a number, or itself as the core."""
        return (self.settle(1.0, [], expr),)

    # region Expansion by node class
    @singledispatchmethod
    def expand(self, expr: Expr) -> tuple[Monomial, ...]:
        """The monomials of `expr`, not yet combined."""
        return self.leaf(self._canonical_children(expr))

    @expand.register
    def _const(self, expr: Const) -> tuple[Monomial, ...]:
        if expr.is_zero:
            return ()
        if isinstance(expr.value, tuple):
            return (Monomial(1.0, (), expr),)
        return (Monomial(float(expr.value), (), None),)

    @expand.register
    def _restricted(self, expr: Restrict) -> tuple[Monomial, ...]:
        if expr.on.codim > 0:
            return self.expand(expr.expr)
        return self.leaf(self._canonical_children(expr))

    @expand.register
    def _indexed(self, expr: Index) -> tuple[Monomial, ...]:
        return self._termwise(expr.expr, lambda core: Index(core, expr.index))

    @expand.register
    def _apply(self, expr: Apply) -> tuple[Monomial, ...]:
        op = expr.op
        summands = op.summands(expr.operands)
        if summands:
            return tuple(
                m.scaled(float(sign))
                for operand, sign in summands
                for m in self.expand(operand)
            )
        rule = next((rule for applies, rule in self.rules if applies(op)), None)
        if rule is not None:
            return rule(expr)
        return self.leaf(self._canonical_children(expr))

    # endregion

    def _tangential(self, expr: Apply) -> tuple[Monomial, ...]:
        """tangential(v, n) term by term: s n has none, s τ is its own."""
        vector, normal = expr.operands
        found = []
        for m in self.expand(vector):
            if m.core is None:
                raise ShapeError(f"{expr.op.name} of a number in {expr}.")
            _, frame = _frame(m.core)
            if frame is not None and frame.of == normal.of:  # type: ignore
                if frame.is_tangential:
                    found.append(m)
                continue
            found.append(
                self.settle(m.coef, list(m.factors), OPS.tangential(m.core, normal))
            )
        return tuple(found)

    def _linear(self, expr: Apply) -> tuple[Monomial, ...]:
        """A linear operator of one argument, applied term by term."""
        return self._termwise(expr.operands[0], expr.op)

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
            tuple(Monomial.sum(Monomial.combine(self.expand(c))) for c in children)
        )

    def _multilinear(self, expr: Apply) -> tuple[Monomial, ...]:
        first, second = (self.expand(a) for a in expr.operands)
        return tuple(
            found for a in first for b in second for found in self._product(expr, a, b)
        )

    def _product(self, expr: Apply, a: Monomial, b: Monomial) -> tuple[Monomial, ...]:
        """The monomials of the operator of `expr` applied to the monomials `a` and
        `b`: none if the product vanishes, else one."""
        op = expr.op
        coef = a.coef * b.coef
        factors = [*a.factors, *b.factors]
        first, second = a.core, b.core
        if first is None or second is None:
            if not op.scales:
                raise ShapeError(f"{op.name} of a number in {expr}.")
            return (self.settle(coef, factors, second if first is None else first),)
        if op.contracts_vectors:
            contracted = _contract_frames(first, second)
            if contracted is not None:
                value, core = contracted
                if value == 0:
                    return ()
                return (self.settle(coef * value, factors, core),)
        if op.commutative and self.shape(first) == () == self.shape(second):
            first, second = sorted((first, second), key=_display_order)
        return (self.settle(coef, factors, op(first, second)),)

    def _derivative(self, expr: Apply) -> tuple[Monomial, ...]:
        operand, along = expr.operands[0], expr.along
        coordinates = set(expr.coordinates())
        found = []
        for m in self.expand(operand):
            outside = [f for f in m.factors if not f.free_coordinates & coordinates]
            inside = [f for f in m.factors if f.free_coordinates & coordinates]
            parts = inside + ([m.core] if m.core is not None else [])
            if not parts:
                continue  # the derivative of a constant
            found.append(
                self.settle(m.coef, outside, expr.op(reduce(OPS.mul, parts), along))
            )
        return tuple(found)


def expand(
    expr: Expr,
    keep: Collection[FunctionSymbol],
    shapes: Mapping[FunctionSymbol, Shape] | None = None,
) -> tuple[Monomial, ...]:
    """`expr` as combined monomials; see the module docstring.

    `keep` holds the symbols that stay in the core (the unknowns and test functions),
    and `shapes` the shapes of symbols whose shape is not declared.
    """
    return Monomial.combine(MonomialExpansion(frozenset(keep), shapes).expand(expr))
