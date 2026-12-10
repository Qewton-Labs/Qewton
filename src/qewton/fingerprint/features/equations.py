"""EquationFeatures: the type and structure of the equations, from their analysis."""

from __future__ import annotations

from collections.abc import Iterator
from functools import reduce

from qewton.equations import AnalysisContext, FunctionSpace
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

    needs = (Needs.CLASSIFIABLE,)
    produces = tuple(EquationFeature)

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        ctx = source.ctx
        yield self.feature(
            EquationFeature.CONSTRAINTS,
            len(ctx.problem.constraints),
            "normalized constraints",
        )
        yield from self._types(ctx)
        yield from self._orders(ctx)
        yield from self._conditions(ctx)
        yield from self._spaces(ctx)
        entries = ctx.batching.entries
        if entries:
            yield self.feature(
                EquationFeature.BATCH_MODES,
                {e.mode for e in entries},
                "; ".join(f"{e.axis.name}: {e.mode.value}" for e in entries),
            )

    def _types(self, ctx: AnalysisContext) -> Iterator[Feature]:
        """PDE types, coupled blocks and linearity."""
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

    def _orders(self, ctx: AnalysisContext) -> Iterator[Feature]:
        """The highest derivatives of the unknowns, and nonlocal terms."""
        classification = ctx.classification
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
        """Inequalities and conditions."""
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

    def _spaces(self, ctx: AnalysisContext) -> Iterator[Feature]:
        """The first-guess function spaces of the unknowns and the strongest of them
        (see `FunctionSpace.stronger`); the strongest is absent without unknowns."""
        spaces = ctx.classification.space_of
        yield self.feature(
            EquationFeature.FUNCTION_SPACES,
            set(spaces.values()),
            "; ".join(f"{u.name}: {s}" for u, s in spaces.items()),
        )
        if not spaces:
            return
        strongest = reduce(FunctionSpace.stronger, spaces.values())
        why = "the strongest first-guess space of an unknown"
        yield self.feature(EquationFeature.MAX_SPACE, strongest, why)
        yield self.feature(EquationFeature.MAX_SPACE_ORDER, strongest.order, why)
