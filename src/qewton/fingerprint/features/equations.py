"""EquationFeatures: the type and structure of the equations, from their analysis."""

from __future__ import annotations

from collections.abc import Iterator

from qewton.equations.analysis import AnalysisContext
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
        yield self.feature(
            EquationFeature.PDE_TYPES,
            classification.pde_types,
            "; ".join(f"{b.subject}: {b.type.value}" for b in classification.blocks),
        )
        yield self.feature(
            EquationFeature.BLOCKS,
            len(classification.blocks),
            "strongly coupled blocks of bulk equations",
        )
        coupled = classification.coupled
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
        yield self.feature(
            EquationFeature.SPACE_ORDER,
            classification.space_order,
            "highest space derivative of an unknown",
        )
        yield self.feature(
            EquationFeature.TIME_ORDER,
            classification.time_order,
            "highest time derivative of an unknown",
        )
        nonlocal_rows = [index + 1 for index in ctx.nonlocal_equations]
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
        complementarities = classification.complementarities
        yield self.feature(
            EquationFeature.COMPLEMENTARITY,
            bool(complementarities),
            f"{len(complementarities)} complementarities",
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
