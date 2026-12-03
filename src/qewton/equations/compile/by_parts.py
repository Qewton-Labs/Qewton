"""Integration by parts: moving derivatives from the unknown onto the test function.

For a term `T` of an equation tested with `w`, the integral of `inner(T, w)` is cut
into interior terms and boundary pieces. A term is cut while one of its unknowns is
differentiated more often than its space allows. Each operator that can be cut has a
rule in `RULES`:

    ∫ div(σ)·w    = -∫ σ : ∇w      + ∮ (σ·n)·w
    ∫ ∇p · w      = -∫ p div w     + ∮ p (w·n)      (p scalar)
    ∫ ∂ᵢp · w     = -∫ p · ∂ᵢw     + ∮ p (nᵢ w)
    ∫ curl A · w  = +∫ A · curl w  + ∮ (n×A)·w      (A a 3-vector)

A rule also says which trace of the test function its boundary integral needs: all of
w for div and ∂ᵢ, only w·n for ∇p, only the tangential part n×w for curl. The boundary
treatment drops a piece where the essential conditions make that trace vanish.

The operand of a derivative is cut whole: in conservation form it is the physical
flux (the total stress 2με + λ tr(ε) I − α p I, data and coupling terms included),
and natural conditions state that flux. A time derivative of a spatial derivative is
swapped first (∂ₜΔu = Δ∂ₜu), since nothing is integrated by parts in time.

A scalar factor of a term moves onto the test function first, so that ν∇u stays
together; a constant one is pulled back out of the derivative. The factor may hold
unknowns, as M(c) in div(M(c)∇μ) or c in c Δu, if they still fit their space after
the move; otherwise the term is kept as it is, with a note.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from qewton.config.variables import Variable
from qewton.equations.analysis.classification.traces import TraceKind
from qewton.equations.analysis.structure.structure import (
    derivative_orders,
    signed_terms,
    spatial_order,
)
from qewton.equations.expr.api import cross, curl, d, div, dot, grad, inner
from qewton.equations.expr.apply import Apply
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import Const, FunctionSymbol, Normal
from qewton.equations.expr.ops import OPS, Operator, Shape, ShapeError
from qewton.equations.expr.wrappers import Index

Flux = Callable[[Expr, Normal, Variable], Expr]


def _normal_component(normal: Normal, axis: Variable) -> Expr:
    """nᵢ for the coordinate `axis`; the normal's coordinate has `axis` as a leaf."""
    (ambient,) = normal.of.axes
    leaves = ambient.leaves
    position = leaves.index(axis)
    return Index(normal, position)


@dataclass(frozen=True)
class Rule:
    """How one operator moves onto the test function.

    `moved` builds the test factor of the interior term from the current one and the
    derivative axes. `flux` builds the boundary integrand's flux from the operand, the
    normal and the axes. `applies` tells from the operand's shape whether the rule is
    valid. `interior_sign` is the sign of the interior term. `trace` is the trace of
    the test function the boundary integral needs. `scalar_test`, if set, says that
    the flux is the operand times a factor of the normal, so that the piece is also
    the operand tested with `scalar_test(test, normal, axes)`: p (w·n) for ∇p.
    """

    moved: Callable[[Expr, Variable], Expr]
    flux: Flux
    applies: Callable[[Shape], bool] = lambda _shape: True
    interior_sign: int = -1
    trace: TraceKind = TraceKind.FULL
    scalar_test: Flux | None = None


RULES: dict[Operator, Rule] = {
    OPS.div: Rule(moved=grad, flux=lambda operand, normal, _axes: dot(operand, normal)),
    OPS.grad: Rule(
        moved=div,
        flux=lambda operand, normal, _axes: operand * normal,
        applies=lambda shape: shape == (),
        trace=TraceKind.NORMAL,
        scalar_test=lambda test, normal, _axes: dot(test, normal),
    ),
    OPS.d: Rule(
        moved=d,
        flux=lambda operand, normal, axis: operand * _normal_component(normal, axis),
        scalar_test=lambda test, normal, axis: _normal_component(normal, axis) * test,
    ),
    OPS.curl: Rule(
        moved=curl,
        flux=lambda operand, normal, _axes: cross(normal, operand),
        applies=lambda shape: shape == (3,),
        interior_sign=1,
        trace=TraceKind.TANGENTIAL,
    ),
}


@dataclass(frozen=True)
class BoundaryPiece:
    """`sign * ∮ inner(rule.flux(operand, n, axes), test)` on any part of the boundary."""

    sign: int
    operand: Expr
    rule: Rule
    axes: Variable
    test: Expr

    def flux(self, operand: Expr, normal: Normal) -> Expr:
        return self.rule.flux(operand, normal, self.axes)

    def scalar_test(self, test: Expr, normal: Normal) -> Expr | None:
        if self.rule.scalar_test is None:
            return None
        return self.rule.scalar_test(test, normal, self.axes)


@dataclass
class Pieces:
    """What integration by parts produced: interior terms, boundary pieces, notes."""

    interior: list[tuple[int, Expr]] = field(default_factory=list)
    boundary: list[BoundaryPiece] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def extend(self, other: Pieces) -> None:
        self.interior += other.interior
        self.boundary += other.boundary
        self.notes += other.notes


def _moved(rule: Rule, test: Expr, axes: Variable) -> Expr:
    """The test factor after the operator moved onto it; a constant factor stays out."""
    if isinstance(test, Apply) and test.op is OPS.mul:
        factor, base = test.operands
        if not factor.free_axes:
            return factor * rule.moved(base, axes)
    return rule.moved(test, axes)


def _commuted(term: Expr, time: Variable | None) -> Expr | None:
    """A time derivative of a spatial derivative with the two swapped, ∂ₜΔu = Δ∂ₜu;
    None for any other term."""
    if not isinstance(term, Apply) or term.op is not OPS.d or time is None:
        return None
    operand = term.operands[0]
    if term.axes != time or not isinstance(operand, Apply) or operand.op not in RULES:
        return None
    if operand.axes == time:
        return None
    return operand.op(d(operand.operands[0], time), operand.axes)


@dataclass(frozen=True)
class Cutter:
    """Cuts terms until every unknown is within the derivative order of its space.

    `allowed` is the highest spatial derivative order of each unknown, `shapes` the
    shape of every function including the test functions.
    """

    allowed: Mapping[FunctionSymbol, int]
    shapes: Mapping[FunctionSymbol, Shape]
    time: Variable | None

    def excess(self, expr: Expr) -> int:
        """How far the spatial derivatives in `expr` exceed what the spaces allow."""
        found = derivative_orders(expr)
        return max(
            (
                spatial_order(orders, self.time) - self.allowed[symbol]
                for symbol, orders in found.items()
                if symbol in self.allowed
            ),
            default=0,
        )

    def cut(self, expr: Expr, test: Expr, sign: int, out: Pieces) -> None:
        """Add the pieces of `sign * ∫ inner(expr, test)` to `out`."""
        for term, term_sign in signed_terms(expr, sign):
            if not (isinstance(term, Const) and term.is_zero):
                self._cut_term(term, test, term_sign, out)

    def pairing(self, term: Expr, test: Expr) -> Expr:
        """inner(term, test); a scalar term of a vector equation acts on every
        component, as in u + 1, so it is spread over the components first."""
        return paired(term, test, self.shapes)

    def _keep(self, term: Expr, test: Expr, sign: int, out: Pieces, note: bool) -> None:
        out.interior.append((sign, self.pairing(term, test)))
        if note:
            out.notes.append(
                f"{term} has more derivatives than its space allows and cannot be "
                "integrated by parts; it is kept as it is."
            )

    def _cut_term(self, term: Expr, test: Expr, sign: int, out: Pieces) -> None:
        if self.excess(inner(term, test)) <= 0:
            out.interior.append((sign, self.pairing(term, test)))
            return
        swapped = _commuted(term, self.time)
        if swapped is not None:
            self.cut(swapped, test, sign, out)
            return
        if self._by_parts(term, test, sign, out) or self._scaled(term, test, sign, out):
            return
        self._keep(term, test, sign, out, note=True)

    def _shape(self, expr: Expr) -> Shape | None:
        return shape_or_none(expr, self.shapes)

    def _by_parts(self, term: Expr, test: Expr, sign: int, out: Pieces) -> bool:
        if not isinstance(term, Apply) or term.op not in RULES:
            return False
        rule = RULES[term.op]
        operand, axes = term.operands[0], term.axes
        if term.op is OPS.d and axes == self.time:
            return False  # never integrate by parts in time
        shape = self._shape(operand)
        if shape is None or not rule.applies(shape):
            return False
        moved = _moved(rule, test, axes)
        trial = Pieces()
        trial.boundary.append(BoundaryPiece(sign, operand, rule, axes, test))
        try:
            self.cut(operand, moved, rule.interior_sign * sign, trial)
        except ShapeError:
            # The moved test factor does not fit the operand's terms, e.g. a
            # divergence of a vector whose terms have other shapes.
            return False
        out.extend(trial)
        return True

    def _scaled(self, term: Expr, test: Expr, sign: int, out: Pieces) -> bool:
        """Move a scalar factor from `term = c * B` onto the test function.

        A factor with unknowns is moved only if the result stays within the spaces.
        """
        if not isinstance(term, Apply) or term.op is not OPS.mul:
            return False
        unknowns = frozenset(self.allowed)
        first, second = term.operands
        candidates = sorted(
            ((first, second), (second, first)),
            key=lambda pair: pair[0].contains(unknowns),
        )
        for factor, rest in candidates:
            if self._shape(factor) != ():
                continue
            trial = Pieces()
            self.cut(rest, factor * test, sign, trial)
            if not factor.contains(unknowns) or self._fits(trial):
                out.extend(trial)
                return True
        return False

    def _fits(self, pieces: Pieces) -> bool:
        return not pieces.notes and all(
            self.excess(expr) <= 0 for _, expr in pieces.interior
        )


def shape_or_none(expr: Expr, shapes: Mapping[FunctionSymbol, Shape]) -> Shape | None:
    """The shape of `expr` with the given `shapes`, None if it is open or the shapes
    in it do not fit (for trial rewrites that may not apply)."""
    try:
        return expr.shape_with(shapes)
    except ShapeError:
        return None


def paired(term: Expr, test: Expr, shapes: Mapping[FunctionSymbol, Shape]) -> Expr:
    """inner(term, test); a scalar term against a non-scalar test function acts on
    every component, as in u + 1, so it is spread over the components first."""
    test_shape = shape_or_none(test, shapes)
    if shape_or_none(term, shapes) == () and test_shape not in (None, ()):
        term = term * Const.full(test_shape, 1.0)  # type: ignore[arg-type]
    return inner(term, test)
