"""`EquationFeatures`: the type and structure of the equations, from the analyses of
the task."""

from __future__ import annotations

from collections.abc import Iterator

from qewton.problems.equations import (
    BatchingAnalysis,
    BatchMode,
    Complementary,
    ConstraintKind,
    CoverageAnalysis,
    DependencyAnalysis,
    Eq,
    KindAnalysis,
    Linearity,
    LinearityAnalysis,
    Nonlinearity,
    OrdersAnalysis,
    PdeType,
    PdeTypeAnalysis,
    Symmetry,
    Task,
)
from qewton.problems.fingerprint.extractors.task import names
from qewton.problems.fingerprint.features import (
    Extractor,
    Feature,
    FeatureKind,
    FeatureName,
)


class EquationFeature(FeatureName):
    """The type and structure of the equations (`EquationFeatures`). The types, the
    nonlinearity and the symmetry are those of the bulk equations with an unknown;
    a task without constraints has none."""

    CONSTRAINTS = "equations.constraints", FeatureKind.INT, "The number of constraints."
    CONSTRAINT_KINDS = (
        "equations.constraint_kinds",
        FeatureKind.CATEGORIES,
        "The kinds of the constraints, by the set they hold on.",
        ConstraintKind,
    )
    LINEARITY = (
        "equations.linearity",
        FeatureKind.CATEGORY,
        "How the constraints together depend on the unknowns.",
        Linearity,
    )
    PDE_TYPES = (
        "equations.pde_types",
        FeatureKind.CATEGORIES,
        "The types of the bulk equations, from their principal parts.",
        PdeType,
    )
    NONLINEARITY = (
        "equations.nonlinearity",
        FeatureKind.CATEGORIES,
        "How the bulk equations depend on the unknowns in their terms of highest "
        "order.",
        Nonlinearity,
    )
    SYMMETRY = (
        "equations.symmetry",
        FeatureKind.CATEGORIES,
        "The symmetry of the spatial operators of the bulk equations.",
        Symmetry,
    )
    SPACE_ORDER = (
        "equations.space_order",
        FeatureKind.INT,
        "The highest spatial derivative of an unknown in a bulk equation.",
    )
    TIME_ORDER = (
        "equations.time_order",
        FeatureKind.INT,
        "The highest time derivative of an unknown in a bulk equation; 0 if "
        "stationary.",
    )
    NONLOCAL = (
        "equations.nonlocal",
        FeatureKind.BOOL,
        "Whether a bulk equation couples values of an unknown at distant points, by "
        "an integral, a mean or a shift.",
    )
    BLOCKS = (
        "equations.blocks",
        FeatureKind.INT,
        "The number of blocks of unknowns that depend on each other.",
    )
    COUPLED = (
        "equations.coupled",
        FeatureKind.BOOL,
        "Whether a block holds several unknowns, as velocity and pressure in Stokes.",
    )
    INEQUALITIES = (
        "equations.inequalities",
        FeatureKind.BOOL,
        "Whether a constraint is an inequality or a complementarity.",
    )
    COMPLEMENTARITY = (
        "equations.complementarity",
        FeatureKind.BOOL,
        "Whether a constraint is a complementarity, as in contact or obstacles.",
    )
    OPEN = (
        "equations.open",
        FeatureKind.INT,
        "The number of unknowns no bulk equation determines, such as an unknown "
        "coefficient.",
    )
    GAPS = (
        "equations.gaps",
        FeatureKind.INT,
        "The number of constraints the unknowns lack, such as a missing boundary "
        "condition.",
    )
    BATCH_MODES = (
        "equations.batch_modes",
        FeatureKind.CATEGORIES,
        "How the varying given functions enter the constraints.",
        BatchMode,
    )


class EquationFeatures(Extractor):
    """The kinds, linearity, types, orders, structure and coverage of the
    constraints."""

    produces = tuple(EquationFeature)

    def extract(self, task: Task) -> Iterator[Feature]:
        report = task.report
        kinds = report[KindAnalysis]
        yield EquationFeature.CONSTRAINTS.feature(len(kinds.kinds))
        yield EquationFeature.CONSTRAINT_KINDS.feature(kinds.kinds)
        linearity = report[LinearityAnalysis]
        coefficients = names(linearity.coefficients)
        yield EquationFeature.LINEARITY.feature(
            linearity.linearity, f"coefficients: {coefficients}" if coefficients else ""
        )
        yield from self._types(report[PdeTypeAnalysis])
        orders = report[OrdersAnalysis]
        yield EquationFeature.SPACE_ORDER.feature(orders.space_order)
        yield EquationFeature.TIME_ORDER.feature(orders.time_order)
        yield EquationFeature.NONLOCAL.feature(orders.is_nonlocal)
        yield from self._structure(task)
        modes = report[BatchingAnalysis].placements
        yield EquationFeature.BATCH_MODES.feature(
            {p.mode for p in modes.values()},
            "; ".join(f"{f}: {p.mode.value}" for f, p in modes.items()),
        )

    def _types(self, types: PdeTypeAnalysis) -> Iterator[Feature]:
        # The type, nonlinearity and symmetry of each bulk equation with an unknown.
        for name, found in (
            (EquationFeature.PDE_TYPES, types.types),
            (EquationFeature.NONLINEARITY, types.nonlinearity),
            (EquationFeature.SYMMETRY, types.symmetry),
        ):
            why = "; ".join(f"{i + 1}: {value.value}" for i, value in found.items())
            yield name.feature(set(found.values()), why)

    def _structure(self, task: Task) -> Iterator[Feature]:
        # The blocks, relations, open unknowns and gaps.
        blocks = task.report[DependencyAnalysis].blocks
        yield EquationFeature.BLOCKS.feature(
            len(blocks), " | ".join(names(block) for block in blocks)
        )
        yield EquationFeature.COUPLED.feature(any(len(block) > 1 for block in blocks))
        relations = task.report[KindAnalysis].relations
        yield EquationFeature.INEQUALITIES.feature(any(r is not Eq for r in relations))
        yield EquationFeature.COMPLEMENTARITY.feature(Complementary in relations)
        open_ = task.report[DependencyAnalysis].open
        yield EquationFeature.OPEN.feature(len(open_), names(open_))
        gaps = task.report[CoverageAnalysis].gaps
        yield EquationFeature.GAPS.feature(
            len(gaps), "; ".join(f"{gap.unknown}: {gap}" for gap in gaps)
        )
