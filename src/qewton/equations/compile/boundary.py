"""Boundary terms of a weak form: what becomes of the pieces integration by parts leaves.

On each region of the boundary of a domain (a part of its partition, or the whole
boundary if it is not partitioned):

1. On a periodic part the pieces cancel with those of the other side.
2. A piece is dropped where its test function vanishes: the essential equality
   conditions of the paired unknown fix the trace of the test function the piece
   needs (`Rule.trace`, `traces.vanishes`). u = 0 lets `∮ (∇u·n) v` go but not the
   `∮ Δu ∂ₙv` of a biharmonic equation, which needs ∂ₙu = 0 as well; u·n = 0 lets
   `∮ p (v·n)` go, n×u = 0 lets `∮ (n×curl u)·v` go, and neither lets the viscous
   `∮ (∂ₙu)·v` go.
3. The other pieces are written as monomials (`expr.monomials`) and grouped by the
   factor they are tested with. A natural or Robin equality condition replaces the
   monomials it states: if they are k times some of its own monomials, for one
   scalar factor k, their sum is -k times its other monomials. So ν∂ₙu = h replaces
   the flux of −ν Δu whether ν stands outside or inside the derivative, a condition
   on Γ × I replaces the flux on Γ, and a traction ν∂ₙu − p n = h replaces the
   viscous and the pressure flux together. A flux `p n` tested with w is also `p`
   tested with `w·n`, so Δu = m states the `∮ Δu ∂ₙv` of a biharmonic equation.
   Conditions are applied in the order in which they replace most. If k holds a
   coefficient, as when ∂ₙu = h states the flux ν∂ₙu of −div(ν∇u), a note says so.
4. Where the essential conditions make the test function tangential (v·n = 0 from
   u·n = 0, on a slip wall or a roller), a piece `∮ F·v` is `∮ tangential(F)·v`, and
   in two dimensions also `∮ (F·τ)(v·τ)`: the normal part of F (the pressure of a
   traction) drops out, and a condition on the tangential traction, written either
   way, states the rest.
5. Monomials no condition states are kept as they are, with a warning. Monomials
   that cancel are dropped.

Inequality conditions are not used: they are reported by the compiler.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from math import isclose

from qewton.config.variables import Variable
from qewton.equations.diagnostics import Diagnostic, info, warning
from qewton.equations.analysis.classification.conditions import (
    ConditionData,
    ConditionKind,
    essential_traces,
)
from qewton.equations.analysis.classification.traces import (
    TraceKind,
    occurrences,
    vanishes,
)
from qewton.equations.analysis.structure.structure import signed_terms
from qewton.equations.compile.by_parts import BoundaryPiece, paired
from qewton.equations.compile.forms import FormTerm, Measure
from qewton.equations.expr.api import dot, inner, tangential
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import (
    Const,
    FrameVector,
    FunctionSymbol,
    Normal,
    Tangent,
)
from qewton.equations.expr.monomials import TOLERANCE, Monomial, combine, expand
from qewton.equations.expr.ops import OPS, Shape
from qewton.equations.expr.wrappers import Restrict
from qewton.equations.geometry.sets import Boundary, SetNode


@dataclass(frozen=True)
class Condition:
    """A boundary condition and the part of the boundary it is on (in space)."""

    data: ConditionData
    on: SetNode

    @property
    def kind(self) -> ConditionKind:
        return self.data.kind


@dataclass(frozen=True)
class BoundaryContext:
    """What the treatment of the boundary of one equation needs to know.

    `boundary` is the boundary of the equation's domain and `regions` the parts its
    terms are treated on (see `WeakFormCompiler.regions`). `test` is the test
    function of `owner`, `components` the number of components of `owner` and `dim`
    the number of spatial coordinates of `owner`. `conditions` are the boundary
    conditions of the problem, `unknowns` all unknowns, `periodic` the sets of the
    periodic declarations, `shapes` the shape of every function including the test
    functions, and `time` the time coordinate or None.
    """

    boundary: Boundary
    regions: tuple[SetNode, ...]
    owner: FunctionSymbol
    test: FunctionSymbol
    components: int
    dim: int
    conditions: tuple[Condition, ...]
    unknowns: frozenset[FunctionSymbol]
    periodic: frozenset[SetNode]
    shapes: Mapping[FunctionSymbol, Shape]
    time: Variable | None = None

    @property
    def normal(self) -> Normal:
        return Normal(self.boundary)

    @property
    def keep(self) -> frozenset[FunctionSymbol]:
        return self.unknowns | {self.test}


@dataclass(frozen=True)
class _Entry:
    """One monomial of the boundary integrand, `monomial` tested with `test`.

    `scalar` and `scalar_test` give the same monomial as a scalar tested with a
    component of the test function, for a flux `p n`; `piece` is where it came from,
    and `test_factors` the factors the test factor carried into the monomial (D in
    the test factor D·v of -D Δc).
    """

    monomial: Monomial
    test: Expr
    scalar: Monomial | None
    scalar_test: Expr | None
    piece: BoundaryPiece
    test_factors: tuple[Expr, ...] = ()
    tangential: bool = False


@dataclass(frozen=True)
class _Ratio:
    """A scalar k = value · numerator / denominator, between two monomials."""

    value: float
    numerator: tuple[Expr, ...]
    denominator: tuple[Expr, ...]

    @staticmethod
    def between(target: Monomial, source: Monomial) -> _Ratio:
        """k with target = k · source; their cores must agree."""
        top, bottom = Counter(target.factors), Counter(source.factors)
        return _Ratio(
            target.coef / source.coef,
            tuple(sorted((top - bottom).elements(), key=str)),
            tuple(sorted((bottom - top).elements(), key=str)),
        )

    def same(self, other: _Ratio) -> bool:
        """Whether two ratios are equal: the same number and the same factors."""
        return (
            isclose(self.value, other.value, rel_tol=TOLERANCE, abs_tol=TOLERANCE)
            and self.numerator == other.numerator
            and self.denominator == other.denominator
        )

    def apply(self, monomial: Monomial) -> tuple[Monomial, list[Expr]]:
        """k · monomial, with the factors of k first, and the factors k divides by
        that do not cancel."""
        own = Counter(monomial.factors)
        cancelled = own & Counter(self.denominator)
        left = Counter(self.denominator) - cancelled
        rest = [f for f in monomial.factors if not _take(cancelled, f)]
        result = Monomial(
            self.value * monomial.coef, self.numerator + tuple(rest), monomial.core
        )
        return result, list(left.elements())


def _take(counter: Counter, item: Expr) -> bool:
    """Remove one `item` from `counter`; whether there was one."""
    if counter[item] > 0:
        counter[item] -= 1
        return True
    return False


def _test_monomials(test: Expr, context: BoundaryContext) -> tuple[Monomial, ...]:
    """The test factor as monomials coefficient · factors · base test expression:
    -(λ + μ)·v gives -λ·v and -μ·v. A test factor that does not split this way is
    one monomial of its own."""
    found = expand(test, context.keep, context.shapes)
    if found and all(m.core is not None for m in found):
        return found
    return (Monomial(1.0, (), test),)


def _entries(piece: BoundaryPiece, context: BoundaryContext) -> list[_Entry]:
    normal = context.normal
    parts = expand(piece.operand, context.keep, context.shapes)
    entries = []
    for test in _test_monomials(piece.test, context):
        scalar_test = piece.scalar_test(test.core, normal)  # type: ignore[arg-type]
        for part in parts:
            fluxes = expand(
                piece.flux(part.to_expr(), normal), context.keep, context.shapes
            )
            for flux in fluxes:
                if flux.core is None:
                    continue
                entries.append(_entry(piece, part, flux, test, scalar_test))
    return entries


def _entry(
    piece: BoundaryPiece,
    part: Monomial,
    flux: Monomial,
    test: Monomial,
    scalar_test: Expr | None,
) -> _Entry:
    """The monomial `flux` of the operand's monomial `part`, tested with `test`."""
    sign = piece.sign * test.coef
    factors = tuple(sorted(flux.factors + test.factors, key=str))
    monomial = Monomial(sign * flux.coef, factors, flux.core)
    scalar = None
    if scalar_test is not None and part.core is not None:
        own = tuple(sorted(part.factors + test.factors, key=str))
        scalar = Monomial(sign * part.coef, own, part.core)
    return _Entry(
        monomial, test.core, scalar, scalar_test, piece, test.factors  # type: ignore
    )


def _plain_vector_test(piece: BoundaryPiece, context: BoundaryContext) -> bool:
    """Whether a piece needs the full trace of the vector test function itself."""
    found = occurrences(piece.test, frozenset({context.test}), context.time)
    return (
        piece.rule.trace is TraceKind.FULL
        and bool(found)
        and max(o.order for o in found) == 0
    )


def _tangential_entries(piece: BoundaryPiece, context: BoundaryContext) -> list[_Entry]:
    """The monomials of `∮ F·v` where v·n = 0: as `∮ tangential(F)·v`, and in two
    dimensions also as `∮ (F·τ)(v·τ)`. The normal part of F, such as the pressure
    in a traction, drops out."""
    normal = context.normal
    entries = []
    for test in _test_monomials(piece.test, context):
        for part in expand(piece.operand, context.keep, context.shapes):
            flux = piece.flux(part.to_expr(), normal)
            for vector in expand(tangential(flux, normal), context.keep, context.shapes):
                if vector.core is not None:
                    entries.append(_tangential_entry(piece, flux, vector, test, context))
    return entries


def _tangential_entry(
    piece: BoundaryPiece,
    flux: Expr,
    vector: Monomial,
    test: Monomial,
    context: BoundaryContext,
) -> _Entry:
    """The monomial `vector` of tangential(flux) tested with `test`, with its 2D form
    (flux·τ) tested with (v·τ)."""
    sign = piece.sign * test.coef
    factors = tuple(sorted(vector.factors + test.factors, key=str))
    monomial = Monomial(sign * vector.coef, factors, vector.core)
    scalar, scalar_test = None, None
    if context.dim == 2:
        tangent = Tangent(context.boundary)
        found = expand(dot(flux, tangent), context.keep, context.shapes)
        if len(found) == 1 and found[0].core is not None:
            own = tuple(sorted(found[0].factors + test.factors, key=str))
            scalar = Monomial(sign * found[0].coef, own, found[0].core)
            scalar_test = dot(test.core, tangent)  # type: ignore[arg-type]
    return _Entry(
        monomial, test.core, scalar, scalar_test, piece, test.factors, True  # type: ignore
    )


def _vanishing(piece: BoundaryPiece, fixed: Counter, context: BoundaryContext) -> bool:
    found = occurrences(piece.test, frozenset({context.test}), context.time)
    if not found:
        return False
    order = max(o.order for o in found)
    return vanishes(fixed, order, piece.rule.trace, context.components, context.dim)


@dataclass(frozen=True)
class _Stated:
    """A condition as monomials, and its terms as written, each with its monomials."""

    monomials: tuple[Monomial, ...]
    terms: tuple[tuple[Expr, int, tuple[Monomial, ...]], ...]


def _stated(condition: Condition, context: BoundaryContext) -> _Stated:
    constraint = condition.data.row.constraint
    terms = []
    for side, side_sign in ((constraint.lhs, 1), (constraint.rhs, -1)):
        for expr, sign in signed_terms(side, side_sign):
            found = expand(expr, context.unknowns, context.shapes)  # type: ignore
            if found:
                terms.append((expr, sign, tuple(m.scaled(sign) for m in found)))
    monomials = combine(m for _, _, found in terms for m in found)
    return _Stated(monomials, tuple(terms))  # type: ignore


@dataclass(frozen=True)
class _Match:
    """Monomials of the integrand that are k times monomials of a condition.

    `used` maps the position of each such monomial (in the list it was matched
    from) to the position of the condition's monomial it is k times."""

    ratio: _Ratio
    used: Mapping[int, int]

    @classmethod
    def best(cls, group: list[Monomial], stated: tuple[Monomial, ...]) -> _Match | None:
        """The ratio k under which the most monomials of `group` are k times
        monomials of `stated`, and which monomial of `stated` each one is; None if
        no core of `group` is stated."""
        best: _Match | None = None
        for first, target in enumerate(group):
            for source_index, source in enumerate(stated):
                if source.core is None or source.core != target.core:
                    continue
                ratio = _Ratio.between(target, source)
                used = {first: source_index}
                for other, monomial in enumerate(group):
                    if other != first:
                        partner = cls._partner(ratio, monomial, stated, used)
                        if partner is not None:
                            used[other] = partner
                if best is None or len(used) > len(best.used):
                    best = cls(ratio, used)
        return best

    @staticmethod
    def _partner(
        ratio: _Ratio, monomial: Monomial, stated: tuple[Monomial, ...], used: Mapping
    ) -> int | None:
        """The position of a monomial of `stated` not yet used that `monomial` is
        `ratio` times, or None."""
        for index, candidate in enumerate(stated):
            if index in used.values() or candidate.core != monomial.core:
                continue
            if ratio.same(_Ratio.between(monomial, candidate)):
                return index
        return None


@dataclass(frozen=True)
class _Choice:
    """The condition that replaces most, the test factor of its group, and the match
    (positions in the remaining entries)."""

    condition: Condition
    stated: _Stated
    test: Expr
    match: _Match


def _restrict_unknowns(expr: Expr, region: SetNode, unknowns: frozenset) -> Expr:
    """`expr` with its largest parts that hold unknowns and no normal restricted to
    `region`: dot(∇u, n) becomes dot((∇u)|, n)."""
    if not expr.contains(unknowns):
        return expr
    if not any(isinstance(node, FrameVector) for node in expr.walk()):
        return Restrict(expr, region)
    children = expr.children()
    return expr.with_children(
        tuple(_restrict_unknowns(c, region, unknowns) for c in children)
    )


def _divided(body: Expr, denominator: Iterable[Expr]) -> Expr:
    """`body` divided by each factor of `denominator`."""
    for factor in denominator:
        body = body * OPS.pow(factor, Const(-1))
    return body


def _term(
    monomial: Monomial, divide: list[Expr], test: Expr, region: SetNode, context
) -> FormTerm:
    """The boundary term ∫_region inner(monomial / divide, test), with the unknowns of
    the monomial restricted to `region`."""
    core = monomial.core
    if core is not None:
        core = _restrict_unknowns(core, region, context.unknowns)
    body = _divided(replace(monomial, core=core).magnitude() or Const(1.0), divide)
    sign = -1 if monomial.coef < 0 else 1
    return FormTerm(sign, paired(body, test, context.shapes), Measure(region))


class _Region:
    """The treatment of the pieces on one region."""

    def __init__(self, region: SetNode, context: BoundaryContext) -> None:
        self.region = region
        self.context = context
        here = [c for c in context.conditions if c.on in (region, context.boundary)]
        self.here = here
        self.natural = [
            c
            for c in here
            if c.data.equality and c.kind in (ConditionKind.NEUMANN, ConditionKind.ROBIN)
        ]
        self.fixed = essential_traces((c.data for c in here), context.owner)
        self.terms: list[FormTerm] = []
        self.notes: list[Diagnostic] = []
        # Whether the test function is tangential here (v·n = 0 but v ≠ 0), as on
        # a slip wall or a roller.
        self.tangential = context.components == context.dim > 1 and (
            vanishes(self.fixed, 0, TraceKind.NORMAL, context.components, context.dim)
            and not vanishes(
                self.fixed, 0, TraceKind.FULL, context.components, context.dim
            )
        )

    def live(self, pieces: list[BoundaryPiece]) -> list[BoundaryPiece]:
        return [p for p in pieces if not _vanishing(p, self.fixed, self.context)]

    def entries(self, piece: BoundaryPiece) -> list[_Entry]:
        """The monomials of a piece; a flux tested with a tangential test function
        is replaced by its tangential part (see `_tangential_entries`)."""
        if self.tangential and _plain_vector_test(piece, self.context):
            return _tangential_entries(piece, self.context)
        return _entries(piece, self.context)

    def substitute(
        self, entries: list[tuple[Monomial, Expr, _Entry]]
    ) -> list[tuple[Monomial, Expr, _Entry]]:
        """Replace what the natural conditions state; return the rest."""
        left = list(entries)
        unused = list(self.natural)
        while left and unused:
            choice = self._choose(left, unused)
            if choice is None:
                break
            unused.remove(choice.condition)
            used = choice.match.used
            stated, ratio = choice.stated, choice.match.ratio
            replaced = {stated.monomials[i].key for i in used.values()}
            if len(replaced) < len(stated.monomials) and _scales_the_flux(
                ratio, [left[i][2] for i in used]
            ):
                self.notes.append(self._scaling_note(choice.condition, ratio))
            self._replace(stated, replaced, ratio, choice.test)
            left = [e for i, e in enumerate(left) if i not in used]
        return left

    def _choose(
        self, left: list[tuple[Monomial, Expr, _Entry]], conditions: list[Condition]
    ) -> _Choice | None:
        """The condition and group in which a condition replaces the most monomials."""
        best: _Choice | None = None
        for condition in conditions:
            stated = _stated(condition, self.context)
            for test in dict.fromkeys(t for _, t, _ in left):
                group = [i for i, (_, t, _) in enumerate(left) if t == test]
                found = _Match.best([left[i][0] for i in group], stated.monomials)
                if found is None:
                    continue
                if best is None or len(found.used) > len(best.match.used):
                    used = {group[g]: s for g, s in found.used.items()}
                    best = _Choice(condition, stated, test, _Match(found.ratio, used))
        return best

    def _replace(self, stated: _Stated, replaced: set, ratio: _Ratio, test: Expr) -> None:
        """Add -k times what the condition states besides the `replaced` monomials:
        each term as written if none of it was replaced, else its other monomials."""
        counts = Counter(m.key for _, _, found in stated.terms for m in found)
        total = {m.key: m for m in stated.monomials}
        done = set(replaced)
        for expr, sign, found in stated.terms:
            keys = [m.key for m in found]
            if not done.intersection(keys) and all(counts[k] == 1 for k in keys):
                self.terms.append(self._written(expr, sign, ratio, test))
                continue
            # A term partly replaced, or sharing monomials with another term: its
            # other monomials, each added up over the condition, once.
            for key in keys:
                if key not in done and key in total:
                    done.add(key)
                    self.terms.append(self._monomial_term(total[key], ratio, test))

    def _monomial_term(self, monomial: Monomial, ratio: _Ratio, test: Expr) -> FormTerm:
        """-k · monomial tested with `test`."""
        scaled, divide = ratio.apply(monomial)
        return _term(scaled.scaled(-1.0), divide, test, self.region, self.context)

    def _written(self, expr: Expr, sign: int, ratio: _Ratio, test: Expr) -> FormTerm:
        """-k · sign · expr, with its restrictions to boundary sets on this region."""
        body = expr.transform(
            lambda node: (
                Restrict(node.expr, self.region)
                if isinstance(node, Restrict)
                and node.on.codim > 0
                and node.on != self.region
                else node
            )
        )
        parts: list[Expr] = list(ratio.numerator)
        magnitude = abs(ratio.value)
        if not isclose(magnitude, 1.0, abs_tol=TOLERANCE):
            parts.insert(0, Const(magnitude))
        for factor in reversed(parts):
            body = factor * body
        body = _divided(body, ratio.denominator)
        value = -ratio.value * sign
        return FormTerm(
            -1 if value < 0 else 1,
            paired(body, test, self.context.shapes),
            Measure(self.region),
        )

    def _scaling_note(self, condition: Condition, ratio: _Ratio) -> Diagnostic:
        times = " · ".join(str(f) for f in ratio.numerator) or "1"
        if ratio.denominator:
            times += " / (" + " · ".join(str(f) for f in ratio.denominator) + ")"
        return info(
            f"On {self.region} the condition is multiplied by {times} to state "
            "the flux of the equation.",
            condition.data.row.constraint,
        )


def _scales_the_flux(ratio: _Ratio, entries: list[_Entry]) -> bool:
    """Whether k holds a factor the test function did not bring along: then the
    condition itself is multiplied by a coefficient of the flux."""
    brought = Counter(entries[0].test_factors)
    for entry in entries[1:]:
        brought &= Counter(entry.test_factors)
    return bool(Counter(ratio.numerator) - brought) or bool(ratio.denominator)


def _combined(entries: list[_Entry]) -> list[tuple[Monomial, Expr, _Entry]]:
    """The entries with equal monomials and test added up; zero sums dropped."""
    totals: dict[tuple, tuple[Monomial, Expr, _Entry]] = {}
    for entry in entries:
        key = (entry.monomial.key, entry.test)
        seen = totals.get(key)
        if seen is None:
            totals[key] = (entry.monomial, entry.test, entry)
        else:
            monomial = replace(seen[0], coef=seen[0].coef + entry.monomial.coef)
            totals[key] = (monomial, entry.test, seen[2])
    return [t for t in totals.values() if abs(t[0].coef) > TOLERANCE]


def _scalar_forms(
    left: list[tuple[Monomial, Expr, _Entry]],
) -> tuple[list[tuple[Monomial, Expr, _Entry]], list[tuple[Monomial, Expr, _Entry]]]:
    """Split into the entries with a scalar form, written in it, and the others."""
    scalar, other = [], []
    for monomial, test, entry in left:
        if entry.scalar is not None and entry.scalar_test is not None:
            ratio = monomial.coef / entry.monomial.coef
            scalar.append((entry.scalar.scaled(ratio), entry.scalar_test, entry))
        else:
            other.append((monomial, test, entry))
    return scalar, other


def boundary_terms(
    pieces: list[BoundaryPiece], context: BoundaryContext
) -> tuple[list[FormTerm], list[Diagnostic]]:
    """The boundary terms of one tested equation, and notes on them.

    `pieces` are the boundary pieces of its integration by parts (`Pieces.boundary`).
    Returns the terms, each over `Measure(region)` of a region of the context, and
    diagnostics: infos for periodic cancellation and for conditions scaled by a
    coefficient, and a warning for each integral that no condition states, which is
    kept as it is.
    """
    terms: list[FormTerm] = []
    notes: list[Diagnostic] = []
    if not pieces:
        return terms, notes
    for region in context.regions:
        if region in context.periodic:
            notes.append(info(f"The boundary terms on {region} cancel.", region))
            continue
        treatment = _Region(region, context)
        live = treatment.live(pieces)
        if not live:
            continue
        entries = [e for p in live for e in treatment.entries(p)]
        combined = _combined(entries)
        left = treatment.substitute(combined)
        scalar, other = _scalar_forms(left)
        if scalar:
            scalar = treatment.substitute(scalar)
            # What no condition states stays in the vector form it came in.
            other += [
                (e.monomial.scaled(m.coef / e.scalar.coef), e.test, e)  # type: ignore
                for m, _, e in scalar
            ]
        terms += treatment.terms
        notes += treatment.notes
        if other:
            notes.append(_unstated(treatment))
            terms += _raw(other, live, treatment)
    return terms, notes


def _raw(other, live: list[BoundaryPiece], treatment: _Region) -> list[FormTerm]:
    """The terms no condition states: as the pieces were, if no condition replaced
    anything and nothing cancelled (on a slip wall the normal part of a piece is zero
    anyway), else as monomials."""
    context, region = treatment.context, treatment.region
    plain = [e for p in live for e in _entries(p, context)]
    untouched = not treatment.terms and len(_combined(plain)) == len(plain)
    if untouched:
        normal = context.normal
        return [
            FormTerm(
                p.sign,
                inner(p.flux(Restrict(p.operand, region), normal), p.test),
                Measure(region),
            )
            for p in live
        ]
    return [_term(m, [], test, region, context) for m, test, _ in other]


def _unstated(treatment: _Region) -> Diagnostic:
    region = treatment.region
    if any(not c.data.equality for c in treatment.here):
        why = "its condition is an inequality, which is not compiled yet"
    elif treatment.here:
        why = "no condition on it states the boundary flux"
    else:
        why = "there is no condition on it"
    return warning(f"The boundary integral on {region} is kept as it is: {why}.", region)
