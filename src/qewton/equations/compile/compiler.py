"""From a task to its weak form: `weak_form(task)`.

Steps: build one test function per unknown, pair every bulk equation with a test
function, integrate each equation tested with it by parts until every unknown is within
the derivative order of its space, treat the boundary terms with the boundary
conditions, and keep what is not part of the form (essential, initial, global
conditions) next to it. What cannot be compiled yet is reported in `diagnostics`.
"""

from __future__ import annotations

import math
from functools import reduce

from qewton.config.variables import Variable
from qewton.equations.analysis.classification.conditions import (
    ConditionKind,
    spatial_dim,
)
from qewton.equations.analysis.classification.rows import Region, Row
from qewton.equations.analysis.classification.spaces import FunctionSpace
from qewton.equations.analysis.context import AnalysisContext
from qewton.equations.analysis.structure.structure import derivative_orders, spatial_order
from qewton.equations.compile.boundary import BoundaryContext, Condition, boundary_terms
from qewton.equations.compile.by_parts import Cutter, Pieces
from qewton.equations.compile.forms import FormTerm, Measure, Residual, WeakProblem
from qewton.equations.diagnostics import Diagnostic, error, info, warning
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.expr.ops import Shape
from qewton.equations.geometry.sets import Boundary, Domain, Part, SetNode, spatial_domain
from qewton.equations.model.constraints import Constraint, Relation
from qewton.equations.model.task import Task


class WeakFormCompiler:
    """Compiles an analysed task into its weak form in space (method of lines).

    Each bulk equality is tested with the test function `v_<u>` of the unknown it is
    paired with (see `AnalysisContext.pairing`) and integrated by parts until every
    unknown fits its function space; its boundary terms are replaced by the natural
    and Robin conditions that state them. Dirichlet conditions go to `essential`,
    initial and global ones to `constraints`. Inequalities, interface conditions,
    equations in time only and equations without a partner are left out and
    reported as errors in `diagnostics`.
    """

    def __init__(self, ctx: AnalysisContext) -> None:
        self.ctx = ctx
        self.problem = ctx.problem
        self.time = ctx.problem.time
        self.unknowns = ctx.task.unknowns
        shapes = dict(ctx.inference.shapes)
        self.tests = {u: self._test_function(u, shapes[u]) for u in self.unknowns}
        shapes.update({self.tests[u]: shapes[u] for u in self.unknowns})
        first = ctx.classification.space_of
        allowed = {u: first.get(u, FunctionSpace.H1).order for u in self.unknowns}
        self.cutter = Cutter(allowed, shapes, self.time)
        self.conditions = tuple(
            Condition(item, part)
            for item in ctx.classification.condition_data
            if item.row.region is Region.BOUNDARY
            and (part := spatial_domain(item.row.constraint.on, self.time)) is not None
        )
        self.periodic = frozenset(
            s for p in self.problem.periodic for s in (p.first, p.second)
        )

    def compile(self) -> WeakProblem:
        """The weak form; problems are reported in its `diagnostics`, never raised."""
        residuals, notes = self._residuals()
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
            owner = self.ctx.pairing.get(row.index)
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
        domain = spatial_domain(row.constraint.on, self.time)
        if domain is None:
            return None, [
                error("An equation in time only is not compiled yet.", row.constraint)
            ]
        test = self.tests[owner]
        pieces = Pieces()
        self.cutter.cut(row.constraint.lhs, test, 1, pieces)
        measure = Measure(domain)
        terms = [FormTerm(sign, expr, measure) for sign, expr in pieces.interior]
        notes = [warning(text, row.constraint) for text in pieces.notes]
        if pieces.boundary and not isinstance(domain, Domain):
            notes.append(
                error(
                    "Integration by parts on a subdomain needs its interface "
                    "conditions, which are not compiled yet.",
                    row.constraint,
                )
            )
        elif pieces.boundary:
            context = self._boundary(domain, owner, test)
            if context.boundary not in context.regions and not self._partitioned(
                context.boundary
            ):
                notes.append(
                    warning(
                        "The boundary has no partition: outside the periodic parts "
                        "its boundary terms are dropped, which assumes a natural "
                        "condition.",
                        context.boundary,
                    )
                )
            extra, more = boundary_terms(pieces.boundary, context)
            terms += extra
            notes += more
        return Residual(owner, test, row.index, tuple(terms)), notes

    def _boundary(
        self, domain: Domain, owner: FunctionSymbol, test: FunctionSymbol
    ) -> BoundaryContext:
        boundary = Boundary(domain)
        return BoundaryContext(
            boundary=boundary,
            regions=self.regions(boundary),
            owner=owner,
            test=test,
            components=math.prod(self.cutter.shapes[owner]),
            dim=spatial_dim(owner, self.time),
            conditions=self.conditions,
            unknowns=frozenset(self.unknowns),
            periodic=self.periodic,
            shapes=dict(self.cutter.shapes),
            time=self.time,
        )

    def regions(self, boundary: Boundary) -> tuple[SetNode, ...]:
        """The parts of `boundary` its boundary terms are treated on: the parts of a
        partition of it, else its periodic parts, else the boundary itself."""
        for partition in self.problem.partitions:
            if partition.whole == boundary:
                return tuple(partition.parts)
        periodic = tuple(
            s for s in self.periodic if isinstance(s, Part) and s.of == boundary
        )
        return tuple(sorted(periodic, key=str)) or (boundary,)

    def _partitioned(self, boundary: Boundary) -> bool:
        return any(p.whole == boundary for p in self.problem.partitions)

    def _others(self) -> tuple[list[Constraint], list[Constraint], list[Diagnostic]]:
        """The essential conditions, the conditions kept as they are, and what is
        left out."""
        data = {item.row.index: item for item in self.ctx.classification.condition_data}
        essential: list[Constraint] = []
        kept: list[Constraint] = []
        notes: list[Diagnostic] = []
        for row in self.ctx.rows:
            constraint, item = row.constraint, data.get(row.index)
            if constraint.rel is not Relation.EQ:
                notes.append(error("Inequalities are not compiled yet.", constraint))
            elif item is not None and item.contact:
                notes.append(
                    error(
                        "A complementarity written as an equality is not compiled yet.",
                        constraint,
                    )
                )
            elif row.region is Region.INTERFACE:
                notes.append(
                    error("Interface conditions are not compiled yet.", constraint)
                )
            elif row.region in (Region.INITIAL, Region.GLOBAL):
                kept.append(constraint)
            elif item is not None and item.kind is ConditionKind.DATA:
                notes.append(
                    info(
                        "A condition on data only is left out of the weak form.",
                        constraint,
                    )
                )
            elif item is not None and item.kind is ConditionKind.DIRICHLET:
                essential.append(constraint)
        return essential, kept, notes

    def _final_spaces(
        self, residuals: tuple[Residual, ...]
    ) -> dict[FunctionSymbol, FunctionSpace]:
        """The space of each unknown that the derivatives left in the form call for."""
        orders: dict[FunctionSymbol, int] = {}
        for residual in residuals:
            for term in residual.terms:
                for symbol, found in derivative_orders(term.integrand).items():
                    if symbol in self.tests:
                        order = spatial_order(found, self.time)
                        orders[symbol] = max(orders.get(symbol, 0), order)
        first = self.ctx.classification.space_of
        spaces = {}
        for symbol, order in orders.items():
            guess = first.get(symbol, FunctionSpace.H1)
            keep = order == 1 and guess in (FunctionSpace.H_DIV, FunctionSpace.H_CURL)
            spaces[symbol] = guess if keep else FunctionSpace.sobolev(order)
        return spaces


def weak_form(task: Task | AnalysisContext) -> WeakProblem:
    """The weak form of `task` (or of an analysed task, reusing its results); see
    `WeakFormCompiler`. Nothing is raised: what cannot be compiled is reported as an
    error in the result's `diagnostics`."""
    return WeakFormCompiler(AnalysisContext.of(task)).compile()
