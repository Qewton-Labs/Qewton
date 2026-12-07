"""Boundary terms of a weak form: what becomes of the pieces integration by parts leaves.

The boundary of a domain is treated part by part: the parts of its partition, else
its periodic parts, else the whole boundary (`BoundaryContext.parts`). On each part
(`PartTreatment`):

1. On a periodic part the pieces cancel with those of the other side.
2. A piece is dropped where its test function vanishes: the essential equality
   conditions of the paired unknown fix the trace of the test function the piece
   needs (`Rule.trace`, `traces.vanishes`). u = 0 lets `∮ (∇u·n) v` go but not the
   `∮ Δu ∂ₙv` of a biharmonic equation, which needs ∂ₙu = 0 as well; u·n = 0 lets
   `∮ p (v·n)` go, n×u = 0 lets `∮ (n×curl u)·v` go, and neither lets the viscous
   `∮ (∂ₙu)·v` go.
3. The other pieces are written as monomials (`TestedMonomial`) and grouped by the
   factor they are tested with. A natural or Robin equality condition replaces the
   monomials it states: if they are k times some of its own monomials, for one
   scalar factor k (`MonomialRatio`, `ConditionMatch`), their sum is -k times its
   other monomials. So ν∂ₙu = h replaces the flux of −ν Δu whether ν stands outside
   or inside the derivative, a condition on Γ × I replaces the flux on Γ, and a
   traction ν∂ₙu − p n = h replaces the viscous and the pressure flux together. A
   flux `p n` tested with w is also `p` tested with `w·n`, so Δu = m states the
   `∮ Δu ∂ₙv` of a biharmonic equation. Conditions are applied in the order in
   which they replace most. If k holds a coefficient, as when ∂ₙu = h states the
   flux ν∂ₙu of −div(ν∇u), a note says so.
4. Where the essential conditions make the test function tangential (v·n = 0 from
   u·n = 0, on a slip wall or a roller), a piece `∮ F·v` is `∮ tangential(F)·v`, and
   in two dimensions also `∮ (F·τ)(v·τ)` (`TangentialFlux`): the normal part of F
   (the pressure of a traction) drops out, and a condition on the tangential
   traction, written either way, states the rest.
5. Monomials no condition states are kept as they are, with a warning. Monomials
   that cancel are dropped.

Inequality conditions are not used: they are reported by the compiler.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace

from qewton.config.variables import Variable
from qewton.equations.analysis import (
    ConditionData,
    TraceKind,
    essential_traces,
    vanishes,
)
from qewton.equations.compile.by_parts import BoundaryPiece, tested
from qewton.equations.compile.forms import FormTerm, Measure
from qewton.equations.diagnostics import Diagnostic, info, warning
from qewton.equations.expr import (
    Const,
    Expr,
    FrameVector,
    FunctionSymbol,
    Monomial,
    MonomialRatio,
    Normal,
    Restrict,
    Tangent,
    dot,
    expand,
    inner,
    tangential,
)
from qewton.equations.geometry import Boundary, SetNode, Shape
from qewton.equations.model import Constraint


@dataclass(frozen=True)
class WrittenTerm:
    """One term of a condition as written, `sign · expr`, and its monomials (with
    the sign)."""

    expr: Expr
    sign: int
    monomials: tuple[Monomial, ...]


@dataclass(frozen=True)
class Condition:
    """A boundary condition and the part of the boundary it is on (in space)."""

    data: ConditionData
    on: SetNode

    @property
    def constraint(self) -> Constraint:
        return self.data.row.constraint

    def expanded(
        self, unknowns: frozenset[FunctionSymbol], shapes: Mapping[FunctionSymbol, Shape]
    ) -> ExpandedCondition:
        """The condition as monomials in `unknowns`; terms without one are left
        out."""
        constraint = self.constraint
        terms = []
        for side, side_sign in ((constraint.lhs, 1), (constraint.rhs, -1)):
            for expr, sign in side.signed_terms(side_sign):
                found = expand(expr, unknowns, shapes)
                if found:
                    terms.append(
                        WrittenTerm(expr, sign, tuple(m.scaled(sign) for m in found))
                    )
        monomials = Monomial.combine(m for term in terms for m in term.monomials)
        return ExpandedCondition(self, monomials, tuple(terms))


@dataclass(frozen=True)
class ExpandedCondition:
    """The condition `condition`, `lhs - rhs = 0`, as combined monomials in the
    unknowns, and its terms as written, each with its own monomials."""

    condition: Condition
    monomials: tuple[Monomial, ...]
    terms: tuple[WrittenTerm, ...]


@dataclass(frozen=True)
class BoundaryContext:
    """What the treatment of the boundary of one equation needs to know.

    `boundary` is the boundary of the equation's domain and `parts` the parts its
    terms are treated on (see `WeakFormCompiler.boundary_parts`). `test` is the test
    function of `owner`, `components` the number of components of `owner` and `dim`
    the number of spatial coordinates of `owner`. `conditions` are the boundary
    conditions of the problem, `unknowns` all unknowns, `periodic` the sets of the
    periodic declarations, `shapes` the shape of every function including the test
    functions, and `time` the time coordinate or None.
    """

    boundary: Boundary
    parts: tuple[SetNode, ...]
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
        """The symbols monomials keep in their core: the unknowns and the test
        function."""
        return self.unknowns | {self.test}

    def expand(self, expr: Expr) -> tuple[Monomial, ...]:
        """`expr` as monomials that keep the unknowns and the test function."""
        return expand(expr, self.keep, self.shapes)

    def test_monomials(self, test: Expr) -> tuple[Monomial, ...]:
        """The test factor `test` as monomials coefficient · factors · base test
        expression: -(λ + μ)·v gives -λ·v and -μ·v. A test factor that does not
        split this way is one monomial of its own."""
        found = self.expand(test)
        if found and all(m.core is not None for m in found):
            return found
        return (Monomial(1.0, (), test),)


@dataclass(frozen=True)
class TestedMonomial:
    """One monomial of a boundary integrand, `monomial` tested with `test`.

    `piece` is the boundary piece it came from and `test_factors` the factors the
    test factor carried into the monomial (D in the test factor D·v of -D Δc).
    `scalar`, if set, is the same monomial written as a scalar tested with a scalar
    test function: `p` tested with `w·n` for a flux `p n`, or `F·τ` tested with
    `v·τ` for a tangential flux in two dimensions.
    """

    monomial: Monomial
    test: Expr
    piece: BoundaryPiece
    test_factors: tuple[Expr, ...]
    scalar: TestedMonomial | None = None

    @classmethod
    def of(
        cls,
        piece: BoundaryPiece,
        flux: Monomial,
        test: Monomial,
        scalar: Monomial | None = None,
        scalar_test: Expr | None = None,
    ) -> TestedMonomial:
        """The flux monomial `flux` of `piece` tested with the test monomial `test`,
        and the scalar form `scalar` tested with `scalar_test` if both are given."""
        sign = piece.sign * test.coef

        def signed(monomial: Monomial) -> Monomial:
            factors = tuple(sorted(monomial.factors + test.factors, key=str))
            return Monomial(sign * monomial.coef, factors, monomial.core)

        scalar_form = None
        if scalar is not None and scalar_test is not None:
            scalar_form = cls(signed(scalar), scalar_test, piece, test.factors)
        core: Expr = test.core  # type: ignore[assignment]
        return cls(signed(flux), core, piece, test.factors, scalar_form)

    @property
    def key(self) -> tuple:
        """What two tested monomials share when they differ only by their
        coefficient."""
        return (self.monomial.key, self.test)

    def with_coef(self, coef: float) -> TestedMonomial:
        """The same tested monomial with the coefficient `coef`; the scalar form
        is scaled along."""
        ratio = coef / self.monomial.coef
        scalar = None
        if self.scalar is not None:
            scalar = self.scalar.with_coef(self.scalar.monomial.coef * ratio)
        return replace(self, monomial=replace(self.monomial, coef=coef), scalar=scalar)

    @staticmethod
    def combined(entries: Sequence[TestedMonomial]) -> list[TestedMonomial]:
        """`entries` with equal monomials and test added up; zero sums dropped."""
        first: dict[tuple, TestedMonomial] = {}
        sums: dict[tuple, float] = {}
        for entry in entries:
            first.setdefault(entry.key, entry)
            sums[entry.key] = sums.get(entry.key, 0.0) + entry.monomial.coef
        return [
            first[key].with_coef(coef)
            for key, coef in sums.items()
            if abs(coef) > Monomial.TOLERANCE
        ]


class FluxForm(ABC):
    """How the flux of a boundary piece is written as tested monomials."""

    def tested_monomials(
        self, piece: BoundaryPiece, context: BoundaryContext
    ) -> list[TestedMonomial]:
        """Every monomial of the flux of `piece`, tested with every monomial of its
        test factor."""
        parts = context.expand(piece.operand)
        return [
            entry
            for test in context.test_monomials(piece.test)
            for part in parts
            for entry in self.tested(piece, part, test, context)
        ]

    @abstractmethod
    def tested(
        self,
        piece: BoundaryPiece,
        part: Monomial,
        test: Monomial,
        context: BoundaryContext,
    ) -> Iterator[TestedMonomial]:
        """The monomials of the flux of the operand's monomial `part`, tested with
        the test monomial `test`."""


class FullFlux(FluxForm):
    """The flux tested with the whole test factor; for a flux `p n` also `p` tested
    with the matching component of the test factor (`Rule.scalar_test`)."""

    def tested(
        self,
        piece: BoundaryPiece,
        part: Monomial,
        test: Monomial,
        context: BoundaryContext,
    ) -> Iterator[TestedMonomial]:
        normal = context.normal
        scalar_test = piece.scalar_test(test.core, normal)  # type: ignore[arg-type]
        scalar = part if part.core is not None else None
        for flux in context.expand(piece.flux(part.to_expr(), normal)):
            if flux.core is not None:
                yield TestedMonomial.of(piece, flux, test, scalar, scalar_test)


class TangentialFlux(FluxForm):
    """`∮ F·v` where v·n = 0: as `∮ tangential(F)·v`, and in two dimensions also as
    `∮ (F·τ)(v·τ)`. The normal part of F, such as the pressure in a traction, drops
    out."""

    def tested(
        self,
        piece: BoundaryPiece,
        part: Monomial,
        test: Monomial,
        context: BoundaryContext,
    ) -> Iterator[TestedMonomial]:
        normal = context.normal
        flux = piece.flux(part.to_expr(), normal)
        scalar, scalar_test = self._along_tangent(flux, test, context)
        for vector in context.expand(tangential(flux, normal)):
            if vector.core is not None:
                yield TestedMonomial.of(piece, vector, test, scalar, scalar_test)

    @staticmethod
    def _along_tangent(
        flux: Expr, test: Monomial, context: BoundaryContext
    ) -> tuple[Monomial | None, Expr | None]:
        """`F·τ` as one monomial and the test `v·τ`, in two dimensions; None and None
        otherwise."""
        if context.dim != Tangent.DIMENSION:
            return None, None
        tangent = Tangent(context.boundary)
        found = context.expand(dot(flux, tangent))
        if len(found) != 1 or found[0].core is None:
            return None, None
        return found[0], dot(test.core, tangent)  # type: ignore[arg-type]


@dataclass(frozen=True)
class ConditionMatch:
    """Tested monomials that are k times monomials of a condition.

    `test` is the test factor they share, `ratio` is k, and `used` maps the position
    of each such monomial (in the list it was matched from) to the position of the
    monomial of the condition `expanded` it is k times.
    """

    expanded: ExpandedCondition
    test: Expr
    ratio: MonomialRatio
    used: Mapping[int, int]

    @classmethod
    def best(
        cls,
        expanded: ExpandedCondition,
        entries: Sequence[TestedMonomial],
        positions: Sequence[int],
    ) -> ConditionMatch | None:
        """The ratio k under which the most of the entries at `positions` (all
        tested with the same factor) are k times monomials of the condition; None
        if no core among them is stated."""
        best: ConditionMatch | None = None
        stated = expanded.monomials
        for first in positions:
            target = entries[first].monomial
            for source_index, source in enumerate(stated):
                if source.core is None or source.core != target.core:
                    continue
                ratio = MonomialRatio.between(target, source)
                used = {first: source_index}
                for other in positions:
                    if other != first:
                        partner = cls._partner(
                            ratio, entries[other].monomial, stated, used
                        )
                        if partner is not None:
                            used[other] = partner
                if best is None or len(used) > len(best.used):
                    best = cls(expanded, entries[first].test, ratio, used)
        return best

    @staticmethod
    def _partner(
        ratio: MonomialRatio,
        monomial: Monomial,
        stated: tuple[Monomial, ...],
        used: Mapping[int, int],
    ) -> int | None:
        """The position of a monomial of `stated` not yet used that `monomial` is
        `ratio` times, or None."""
        for index, candidate in enumerate(stated):
            if index in used.values() or candidate.core != monomial.core:
                continue
            if ratio.same(MonomialRatio.between(monomial, candidate)):
                return index
        return None

    @property
    def condition(self) -> Condition:
        return self.expanded.condition

    @property
    def replaced(self) -> set:
        """The keys of the condition's monomials the match replaces."""
        return {self.expanded.monomials[i].key for i in self.used.values()}

    def scales_the_flux(self, entries: Sequence[TestedMonomial]) -> bool:
        """Whether k holds a factor the test function did not bring along to the
        matched `entries`: then the condition itself is multiplied by a coefficient
        of the flux."""
        matched = [entries[i] for i in self.used]
        brought = Counter(matched[0].test_factors)
        for entry in matched[1:]:
            brought &= Counter(entry.test_factors)
        return bool(Counter(self.ratio.numerator) - brought) or bool(
            self.ratio.denominator
        )


def _restrict_unknowns(expr: Expr, part: SetNode, unknowns: frozenset) -> Expr:
    """`expr` with its largest parts that hold unknowns and no normal restricted to
    `part`: dot(∇u, n) becomes dot((∇u)|, n)."""
    if not expr.contains(unknowns):
        return expr
    if not any(isinstance(node, FrameVector) for node in expr.walk()):
        return Restrict(expr, part)
    children = expr.children()
    return expr.with_children(
        tuple(_restrict_unknowns(c, part, unknowns) for c in children)
    )


class PartTreatment:
    """The treatment of the boundary pieces of one tested equation on one part of
    the boundary (steps 2 to 5 of the module docstring).

    `here` are the conditions on the part or on the whole boundary, `natural` those
    that state natural traces (as monomials), and `fixed` the traces of the test
    function their essential conditions fix. `terms`, `notes` and `used` collect the
    boundary terms, the notes on them and the natural conditions that replaced some.
    """

    def __init__(self, part: SetNode, context: BoundaryContext) -> None:
        self.part = part
        self.context = context
        self.here = [c for c in context.conditions if c.on in (part, context.boundary)]
        self.natural = [
            c.expanded(context.unknowns, context.shapes)
            for c in self.here
            if c.data.natural
        ]
        self.fixed = essential_traces((c.data for c in self.here), context.owner)
        self.terms: list[FormTerm] = []
        self.notes: list[Diagnostic] = []
        self.used: list[Condition] = []

    @property
    def tangential_test(self) -> bool:
        """Whether the test function is tangential here (v·n = 0 but v ≠ 0), as on
        a slip wall or a roller."""
        context = self.context
        components, dim = context.components, context.dim
        return (
            components == dim > 1
            and vanishes(self.fixed, 0, TraceKind.NORMAL, components, dim)
            and not vanishes(self.fixed, 0, TraceKind.FULL, components, dim)
        )

    def treat(self, pieces: Sequence[BoundaryPiece]) -> None:
        """Add the boundary terms of `pieces` on this part, and the notes on them."""
        live = [p for p in pieces if not self._vanishes(p)]
        if not live:
            return
        entries = TestedMonomial.combined(
            [e for p in live for e in self.flux_form(p).tested_monomials(p, self.context)]
        )
        replaced = self.substitute(entries)
        left = [e for i, e in enumerate(entries) if i not in replaced]
        scalar = [e for e in left if e.scalar is not None]
        other = [e for e in left if e.scalar is None]
        if scalar:
            replaced = self.substitute([e.scalar for e in scalar])  # type: ignore[misc]
            # What no condition states stays in the vector form it came in.
            other += [e for i, e in enumerate(scalar) if i not in replaced]
        if other:
            self.notes.append(self._unstated())
            self.terms += self._kept(other, live)

    def flux_form(self, piece: BoundaryPiece) -> FluxForm:
        """How the flux of `piece` is tested here: a flux tested with the plain
        vector test function is replaced by its tangential part where the test
        function is tangential."""
        plain = (
            piece.rule.trace is TraceKind.FULL
            and piece.test_order(self.context.test, self.context.time) == 0
        )
        return TangentialFlux() if plain and self.tangential_test else FullFlux()

    def _vanishes(self, piece: BoundaryPiece) -> bool:
        """Whether the trace of the test function that `piece` needs vanishes."""
        context = self.context
        order = piece.test_order(context.test, context.time)
        if order is None:
            return False
        return vanishes(
            self.fixed, order, piece.rule.trace, context.components, context.dim
        )

    def substitute(self, entries: Sequence[TestedMonomial]) -> frozenset[int]:
        """Replace what the natural conditions state among `entries`; return the
        positions of the replaced entries."""
        replaced: set[int] = set()
        unused = list(self.natural)
        while unused and len(replaced) < len(entries):
            match = self._best_match(entries, replaced, unused)
            if match is None:
                break
            unused.remove(match.expanded)
            self.used.append(match.condition)
            keys = match.replaced
            if len(keys) < len(match.expanded.monomials) and match.scales_the_flux(
                entries
            ):
                self.notes.append(self._scaling_note(match))
            self._replace(match.expanded, keys, match.ratio, match.test)
            replaced.update(match.used)
        return frozenset(replaced)

    def _best_match(
        self,
        entries: Sequence[TestedMonomial],
        replaced: set[int],
        conditions: list[ExpandedCondition],
    ) -> ConditionMatch | None:
        """The condition and test factor with which a condition replaces the most of
        the entries not yet replaced."""
        remaining = [i for i in range(len(entries)) if i not in replaced]
        best: ConditionMatch | None = None
        for condition in conditions:
            for test in dict.fromkeys(entries[i].test for i in remaining):
                group = [i for i in remaining if entries[i].test == test]
                found = ConditionMatch.best(condition, entries, group)
                if found is not None and (
                    best is None or len(found.used) > len(best.used)
                ):
                    best = found
        return best

    def _replace(
        self, expanded: ExpandedCondition, replaced: set, ratio: MonomialRatio, test: Expr
    ) -> None:
        """Add -k times what the condition states besides the `replaced` monomials:
        each term as written if none of it was replaced, else its other monomials."""
        counts = Counter(m.key for term in expanded.terms for m in term.monomials)
        total = {m.key: m for m in expanded.monomials}
        done = set(replaced)
        for term in expanded.terms:
            keys = [m.key for m in term.monomials]
            if not done.intersection(keys) and all(counts[k] == 1 for k in keys):
                self.terms.append(self._written(term, ratio, test))
                continue
            # A term partly replaced, or sharing monomials with another term: its
            # other monomials, each added up over the condition, once.
            for key in keys:
                if key not in done and key in total:
                    done.add(key)
                    scaled, divide = ratio.apply(total[key])
                    self.terms.append(self._term(scaled.scaled(-1.0), divide, test))

    def _term(self, monomial: Monomial, divide: Sequence[Expr], test: Expr) -> FormTerm:
        """The boundary term ∫ inner(monomial / divide, test) over this part, with
        the unknowns of the monomial restricted to it."""
        core = monomial.core
        if core is not None:
            core = _restrict_unknowns(core, self.part, self.context.unknowns)
        magnitude = replace(monomial, core=core).magnitude() or Const(1.0)
        body = MonomialRatio.divided(magnitude, divide)
        sign = -1 if monomial.coef < 0 else 1
        return FormTerm(sign, tested(body, test, self.context.shapes), Measure(self.part))

    def _written(self, term: WrittenTerm, ratio: MonomialRatio, test: Expr) -> FormTerm:
        """-k · sign · expr of a term as written, with its restrictions to boundary
        sets on this part."""
        body = term.expr.transform(
            lambda node: (
                Restrict(node.expr, self.part)
                if isinstance(node, Restrict)
                and node.on.codim > 0
                and node.on != self.part
                else node
            )
        )
        value = -ratio.value * term.sign
        return FormTerm(
            -1 if value < 0 else 1,
            tested(ratio.magnitude_times(body), test, self.context.shapes),
            Measure(self.part),
        )

    def _kept(
        self, other: Sequence[TestedMonomial], live: Sequence[BoundaryPiece]
    ) -> list[FormTerm]:
        """The terms no condition states: as the pieces were, if no condition
        replaced anything and nothing cancelled (on a slip wall the normal part of a
        piece is zero anyway), else as monomials."""
        context, part = self.context, self.part
        plain = [e for p in live for e in FullFlux().tested_monomials(p, context)]
        if not self.terms and len(TestedMonomial.combined(plain)) == len(plain):
            normal = context.normal
            return [
                FormTerm(
                    p.sign,
                    inner(p.flux(Restrict(p.operand, part), normal), p.test),
                    Measure(part),
                )
                for p in live
            ]
        return [self._term(e.monomial, (), e.test) for e in other]

    def _scaling_note(self, match: ConditionMatch) -> Diagnostic:
        return info(
            f"On {self.part} the condition is multiplied by {match.ratio} to state "
            "the flux of the equation.",
            match.condition.constraint,
        )

    def _unstated(self) -> Diagnostic:
        if any(not c.data.equality for c in self.here):
            why = "its condition is an inequality, which is not compiled yet"
        elif self.here:
            why = "no condition on it states the boundary flux"
        else:
            why = "there is no condition on it"
        return warning(
            f"The boundary integral on {self.part} is kept as it is: {why}.", self.part
        )


@dataclass
class BoundaryTerms:
    """The boundary terms of one tested equation, each over `Measure(part)` of a
    part of its boundary; the diagnostics on them (infos for periodic cancellation
    and for conditions scaled by a coefficient, a warning for each integral that no
    condition states, which is kept as it is); and the natural conditions that
    stated some of them."""

    terms: list[FormTerm] = field(default_factory=list)
    notes: list[Diagnostic] = field(default_factory=list)
    used: list[ConditionData] = field(default_factory=list)

    @classmethod
    def of(
        cls, pieces: Sequence[BoundaryPiece], context: BoundaryContext
    ) -> BoundaryTerms:
        """The boundary terms of the boundary pieces `pieces` of an integration by
        parts (`Pieces.boundary`)."""
        found = cls()
        if not pieces:
            return found
        for part in context.parts:
            if part in context.periodic:
                found.notes.append(info(f"The boundary terms on {part} cancel.", part))
                continue
            treatment = PartTreatment(part, context)
            treatment.treat(pieces)
            found.terms += treatment.terms
            found.notes += treatment.notes
            found.used += [c.data for c in treatment.used]
        return found
