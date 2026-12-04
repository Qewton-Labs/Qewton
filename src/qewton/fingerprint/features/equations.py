"""EquationFeatures: the type and structure of the equations, from their analysis."""

from __future__ import annotations

from collections.abc import Iterator

from qewton.equations.analysis.classification.rows import Region
from qewton.equations.analysis.context import AnalysisContext
from qewton.equations.model.constraints import Relation
from qewton.equations.analysis.structure.structure import nonlocal_axes
from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import EquationFeature
from qewton.fingerprint.features.source import FingerprintSource, Needs


class EquationFeatures(FeatureExtractor):
    """PDE types, orders, linearity, coupling, conditions and how parameters enter.

    Blocks are the strongly coupled blocks that hold a bulk equation; orders and
    nonlocal terms are read from the bulk equations; conditions are all constraints
    that are not bulk equations.
    """

    needs = (Needs.EQUATIONS,)
    produces = tuple(EquationFeature)

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        ctx = source.ctx
        yield self.feature(
            EquationFeature.CONSTRAINTS,
            len(ctx.problem.constraints),
            "normalized constraints",
        )
        yield from self._structure(ctx)
        yield from self._conditions(ctx)

    def _structure(self, ctx: AnalysisContext) -> Iterator[Feature]:
        """PDE types, coupled blocks, linearity, orders and nonlocal terms."""
        classification = ctx.classification
        time = ctx.problem.time
        bulk = [row for row in ctx.rows if row.region is Region.BULK]
        indices = {row.index for row in bulk}
        yield self.feature(
            EquationFeature.PDE_TYPES,
            classification.pde_types,
            "; ".join(f"{b.subject}: {b.type.value}" for b in classification.blocks),
        )
        blocks = [
            b
            for b in ctx.coupling.blocks
            if any(e.constraint in indices for e in b.equations)
        ]
        yield self.feature(
            EquationFeature.BLOCKS,
            len(blocks),
            "strongly coupled blocks of bulk equations",
        )
        coupled = any(len(b.symbols) > 1 for b in blocks)
        yield self.feature(
            EquationFeature.COUPLED,
            coupled,
            (
                "a block couples several unknowns"
                if coupled
                else "each block has one unknown"
            ),
        )
        yield self.feature(
            EquationFeature.LINEAR,
            not ctx.nonlinear,
            (
                "an unknown enters nonlinearly"
                if ctx.nonlinear
                else "the unknowns enter linearly"
            ),
        )
        space = max((r.top_space_order(time) for r in bulk), default=0)
        yield self.feature(
            EquationFeature.SPACE_ORDER, space, "highest space derivative of an unknown"
        )
        temporal = max((r.top_time_order(time) for r in bulk), default=0)
        yield self.feature(
            EquationFeature.TIME_ORDER, temporal, "highest time derivative of an unknown"
        )
        unknowns = frozenset(ctx.task.unknowns)
        nonlocal_rows = [
            r.index + 1
            for r in bulk
            if any(nonlocal_axes(side, unknowns) for side in r.constraint.sides)
        ]
        yield self.feature(
            EquationFeature.NONLOCAL,
            bool(nonlocal_rows),
            (
                f"integrals or shifts of unknowns in equations {nonlocal_rows}"
                if nonlocal_rows
                else "local operators"
            ),
        )

    def _conditions(self, ctx: AnalysisContext) -> Iterator[Feature]:
        """Inequalities, conditions, function spaces and batch modes."""
        classification = ctx.classification
        yield self.feature(
            EquationFeature.INEQUALITIES,
            bool(classification.relations),
            f"{len(classification.relations)} inequalities or complementarities",
        )
        complementarity = [
            r for r in classification.relations if r.relation is Relation.COMPLEMENTARITY
        ]
        contact = [c for c in classification.conditions if c.contact]
        yield self.feature(
            EquationFeature.COMPLEMENTARITY,
            bool(complementarity or contact),
            f"{len(complementarity) + len(contact)} complementarities",
        )
        kinds = [c.kind for c in classification.conditions]
        yield self.feature(
            EquationFeature.CONDITIONS,
            len(kinds),
            "constraints that are not bulk equations",
        )
        yield self.feature(
            EquationFeature.CONDITION_KINDS,
            set(kinds),
            self.listed({k.value for k in kinds}),
        )
        yield self.feature(
            EquationFeature.CONDITIONS_MISSING,
            classification.missing_conditions,
            "conditions needed but not given, per unknown",
        )
        spaces = classification.space_of
        yield self.feature(
            EquationFeature.FUNCTION_SPACES,
            {str(s) for s in spaces.values()},
            "; ".join(f"{u.name}: {s}" for u, s in spaces.items()),
        )
        strongest = max(spaces.values(), key=lambda space: space.rank, default=None)
        yield self.feature(
            EquationFeature.MAX_SPACE,
            str(strongest) if strongest is not None else "none",
            "the strongest first-guess space of an unknown",
        )
        entries = ctx.batching.entries
        yield self.feature(
            EquationFeature.BATCH_MODES,
            {e.mode for e in entries},
            "; ".join(f"{e.axis.name}: {e.mode.value}" for e in entries)
            or "nothing varies",
        )
