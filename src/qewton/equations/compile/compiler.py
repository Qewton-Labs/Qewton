"""From a task to its weak form: `weak_form(task)`.

Steps: build one test function per unknown, pair every bulk equation with a test
function, integrate each equation tested with it by parts until every unknown is within
the derivative order of its space, treat the boundary terms with the boundary
conditions, and keep what is not part of the form (essential, initial, global
conditions) next to it (`Treatment`). What cannot be compiled yet is reported in
`diagnostics`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from functools import reduce

from qewton.config.variables import Variable
from qewton.equations.analysis import (
    AnalysisContext,
    ConditionData,
    ConditionKind,
    FunctionSpace,
    Region,
    Row,
)
from qewton.equations.compile.boundary import BoundaryContext, BoundaryTerms, Condition
from qewton.equations.compile.by_parts import BoundaryPiece, Cutter, Pieces
from qewton.equations.compile.forms import FormTerm, Measure, Residual, WeakProblem
from qewton.equations.diagnostics import Diagnostic, Severity, error, warning
from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import Shape, Boundary, SetNode
from qewton.equations.model import Constraint, Relation, Task


class Placement(Enum):
    """Where the weak form puts a constraint."""

    FORM = "in the form"
    ESSENTIAL = "imposed on the space"
    KEPT = "kept next to the form"
    LEFT_OUT = "left out"


@dataclass(frozen=True)
class Treatment:
    """What the weak form does with a constraint: where it goes, and for one left
    out the severity and message of the diagnostic that says why."""

    placement: Placement
    severity: Severity | None = None
    message: str = ""

    def diagnostic(self, constraint: Constraint) -> Diagnostic | None:
        """The diagnostic on `constraint` treated this way; None if there is none."""
        if self.severity is None:
            return None
        return Diagnostic(self.severity, self.message, constraint)

    @classmethod
    def of(cls, constraint: Constraint, item: ConditionData | None) -> Treatment:
        """The treatment of `constraint`; `item` is its condition data, None for a
        bulk equation."""
        if constraint.rel is not Relation.EQ:
            return INEQUALITY
        if item is None:
            return IN_FORM
        if not item.equality:
            return COMPLEMENTARITY
        return _BY_KIND[item.kind]


IN_FORM = Treatment(Placement.FORM)
ESSENTIAL = Treatment(Placement.ESSENTIAL)
KEPT = Treatment(Placement.KEPT)
INEQUALITY = Treatment(
    Placement.LEFT_OUT, Severity.ERROR, "Inequalities are not compiled yet."
)
COMPLEMENTARITY = Treatment(
    Placement.LEFT_OUT,
    Severity.ERROR,
    "A complementarity written as an equality is not compiled yet.",
)
INTERFACE = Treatment(
    Placement.LEFT_OUT, Severity.ERROR, "Interface conditions are not compiled yet."
)
DATA_ONLY = Treatment(
    Placement.LEFT_OUT,
    Severity.INFO,
    "A condition on data only is left out of the weak form.",
)

# The treatment of an equality condition of each kind.
_BY_KIND = {
    ConditionKind.DIRICHLET: ESSENTIAL,
    ConditionKind.NEUMANN: IN_FORM,
    ConditionKind.ROBIN: IN_FORM,
    ConditionKind.PERIODIC: IN_FORM,
    ConditionKind.INTERFACE_VALUE: INTERFACE,
    ConditionKind.INTERFACE_FLUX: INTERFACE,
    ConditionKind.INITIAL: KEPT,
    ConditionKind.GLOBAL: KEPT,
    ConditionKind.DATA: DATA_ONLY,
}


class WeakFormCompiler:
    """Compiles an analysed task into its weak form in space (method of lines).

    Each bulk equality is tested with the test function `v_<u>` of the unknown it is
    paired with (see `AnalysisContext.partners`) and integrated by parts until every
    unknown fits its function space; its boundary terms are replaced by the natural
    and Robin conditions that state them. Dirichlet conditions go to `essential`,
    initial and global ones to `constraints` (see `Treatment`). Inequalities,
    interface conditions, equations in time only, equations on a product of separate
    spatial domains and equations without a partner are left out and reported as
    errors in `diagnostics`; natural conditions that state no boundary term are
    reported as warnings. `stated` collects the natural conditions that stated
    boundary terms.
    """

    def __init__(self, ctx: AnalysisContext) -> None:
        self.ctx = ctx
        self.problem = ctx.problem
        self.time = ctx.problem.time
        self.unknowns = ctx.task.unknowns
        shapes = dict(ctx.inference.shapes)
        self.tests = {u: self._test_function(u, shapes[u]) for u in self.unknowns}
        shapes.update({self.tests[u]: shapes[u] for u in self.unknowns})
        classification = ctx.classification
        allowed = {u: classification.space(u).order for u in self.unknowns}
        self.cutter = Cutter(allowed, shapes, self.time)
        self.conditions = tuple(
            Condition(item, part)
            for item in ctx.classification.conditions
            if item.row.region is Region.BOUNDARY
            and item.row.constraint.on is not None
            and (part := item.row.constraint.on.spatial_factor(self.time)) is not None
        )
        self.periodic = frozenset(
            s for p in self.problem.periodic for s in (p.first, p.second)
        )
        self.stated: list[ConditionData] = []

    def compile(self) -> WeakProblem:
        """The weak form; problems are reported in its `diagnostics`, never raised."""
        residuals, notes = self._residuals()
        notes += self._unstated_conditions()
        essential, kept, skipped = self._others()
        return WeakProblem(
            self.unknowns,
            self.tests,
            self._final_spaces(residuals),
            residuals,
            tuple(essential),
            self.problem.periodic,
            tuple(kept),
            self.time,
            tuple(notes + skipped),
        )

    def _test_function(self, unknown: FunctionSymbol, shape: Shape) -> FunctionSymbol:
        """`v_<name>`, with the shape of the unknown and its spatial inputs only."""
        space = [a for a in unknown.coordinates() if a != self.time]
        inputs = reduce(lambda a, b: a * b, space) if space else None
        if not shape:
            dim: int | tuple[int, ...] = 1
        else:
            dim = shape[0] if len(shape) == 1 else shape
        return FunctionSymbol(Variable(f"v_{unknown.name}", dim=dim), inputs)

    def _residuals(self) -> tuple[tuple[Residual, ...], list[Diagnostic]]:
        """One residual per bulk equality, tested with its partner's test function."""
        residuals: list[Residual] = []
        notes: list[Diagnostic] = []
        for row in self.ctx.rows:
            if row.region is not Region.BULK or row.constraint.rel is not Relation.EQ:
                continue
            owner = self.ctx.partners.get(row.constraint_index)
            if owner is None:
                notes.append(
                    error(
                        "No unknown with its number of components to test with.",
                        row.constraint,
                    )
                )
                continue
            residual, found = self.residual(row, owner)
            notes += found
            if residual is not None:
                residuals.append(residual)
        return tuple(residuals), notes

    def residual(
        self, row: Row, owner: FunctionSymbol
    ) -> tuple[Residual | None, list[Diagnostic]]:
        """The residual of the bulk equation `row` tested with the test function of
        `owner`, and what was noticed; None if it cannot be compiled."""
        constraint = row.constraint
        unsupported = self._unsupported_set(constraint)
        if unsupported is not None:
            return None, [unsupported]
        domain = constraint.spatial_factor(self.time)
        assert domain is not None
        test = self.tests[owner]
        pieces = Pieces()
        self.cutter.cut(constraint.lhs, test, 1, pieces)
        measure = Measure(domain)
        terms = [FormTerm(sign, expr, measure) for sign, expr in pieces.interior]
        notes = [warning(text, constraint) for text in pieces.notes]
        if pieces.boundary:
            found = self._boundary_terms(domain, owner, constraint, pieces.boundary)
            terms += found.terms
            notes += found.notes
            self.stated += found.used
        return Residual(owner, test, row.constraint_index, tuple(terms)), notes

    def _unsupported_set(self, constraint: Constraint) -> Diagnostic | None:
        """The error for a bulk equation whose set the weak form does not support
        yet: one in time only, or one on a product of separate spatial domains."""
        factors = (
            () if constraint.on is None else constraint.on.spatial_factors(self.time)
        )
        if not factors:
            return error("An equation in time only is not compiled yet.", constraint)
        if len(factors) > 1:
            return error(
                f"An equation on a product of separate spatial domains "
                f"({' × '.join(str(f) for f in factors)}) is not compiled yet: its "
                "boundary is not one boundary with one normal. Pose it on one domain "
                "whose coordinate holds all spatial coordinates.",
                constraint,
            )
        return None

    def _boundary_terms(
        self,
        domain: SetNode,
        owner: FunctionSymbol,
        constraint: Constraint,
        pieces: list[BoundaryPiece],
    ) -> BoundaryTerms:
        """The boundary terms of the boundary pieces of `constraint` on the boundary
        of `domain`, tested with the test function of `owner`."""
        if domain.whole != domain:
            message = (
                "Integration by parts on a subdomain needs its interface conditions, "
                "which are not compiled yet."
            )
            return BoundaryTerms(notes=[error(message, constraint)])
        context = self._boundary(Boundary(domain), owner)
        notes = []
        partition = self.problem.partition_of(context.boundary)
        if context.boundary not in context.parts and partition is None:
            notes.append(
                warning(
                    "The boundary has no partition: outside the periodic parts "
                    "its boundary terms are dropped, which assumes a natural "
                    "condition.",
                    context.boundary,
                )
            )
        try:
            found = BoundaryTerms.of(pieces, context)
        except ValueError as problem:
            message = f"The boundary terms cannot be compiled: {problem}"
            return BoundaryTerms(notes=notes + [error(message, constraint)])
        found.notes[:0] = notes
        return found

    def _boundary(self, boundary: Boundary, owner: FunctionSymbol) -> BoundaryContext:
        return BoundaryContext(
            boundary=boundary,
            parts=self.boundary_parts(boundary),
            owner=owner,
            test=self.tests[owner],
            components=math.prod(self.cutter.shapes[owner]),
            dim=owner.spatial_dim(self.time),
            conditions=self.conditions,
            unknowns=frozenset(self.unknowns),
            periodic=self.periodic,
            shapes=dict(self.cutter.shapes),
            time=self.time,
        )

    def boundary_parts(self, boundary: Boundary) -> tuple[SetNode, ...]:
        """The parts of `boundary` its boundary terms are treated on: the parts of a
        partition of it, else its periodic parts, else the boundary itself."""
        partition = self.problem.partition_of(boundary)
        if partition is not None:
            return tuple(partition.parts)
        periodic = tuple(
            s for s in self.periodic if s != boundary and s.whole == boundary
        )
        return tuple(sorted(periodic, key=str)) or (boundary,)

    def _unstated_conditions(self) -> list[Diagnostic]:
        """A warning for every natural condition that stated no boundary term of the
        weak form."""
        return [
            warning(
                "The condition states a natural trace, but no boundary term of the "
                "weak form: it is left out.",
                item.row.constraint,
            )
            for item in self.ctx.classification.conditions
            if item.natural and item not in self.stated
        ]

    def _others(self) -> tuple[list[Constraint], list[Constraint], list[Diagnostic]]:
        """The essential conditions, the conditions kept as they are, and the
        diagnostics on what is left out (see `Treatment`)."""
        data = {
            item.row.constraint_index: item for item in self.ctx.classification.conditions
        }
        placed: dict[Placement, list[Constraint]] = {p: [] for p in Placement}
        notes: list[Diagnostic] = []
        for row in self.ctx.rows:
            constraint = row.constraint
            treatment = Treatment.of(constraint, data.get(row.constraint_index))
            placed[treatment.placement].append(constraint)
            note = treatment.diagnostic(constraint)
            if note is not None:
                notes.append(note)
        return placed[Placement.ESSENTIAL], placed[Placement.KEPT], notes

    def _final_spaces(
        self, residuals: tuple[Residual, ...]
    ) -> dict[FunctionSymbol, FunctionSpace]:
        """The space of each unknown that the derivatives left in the form call for."""
        orders: dict[FunctionSymbol, int] = {}
        for residual in residuals:
            for term in residual.terms:
                for symbol, found in term.integrand.derivative_orders().items():
                    if symbol in self.tests:
                        order = found.spatial(self.time)
                        orders[symbol] = max(orders.get(symbol, 0), order)
        classification = self.ctx.classification
        return {
            symbol: classification.space(symbol).for_order(order)
            for symbol, order in orders.items()
        }


def weak_form(task: Task | AnalysisContext) -> WeakProblem:
    """The weak form of `task` (or of an analysed task, reusing its results); see
    `WeakFormCompiler`. Nothing is raised: what cannot be compiled is reported as an
    error in the result's `diagnostics`."""
    return WeakFormCompiler(AnalysisContext.of(task)).compile()
