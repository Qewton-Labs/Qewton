"""The built-in approaches.

Each approach states what it needs (`requires`) and when it works well (`prefers`)
as conditions on features. A preference has a weight: 1 for a minor point, 2 for an
important one, 3 for a strong one. To add an approach, subclass `Approach` in any
module that is imported; see the README.
"""

from __future__ import annotations

from qewton.algorithms import FCN, FCNDeepONet, PCANet, FNO
from qewton.backends import FEMBackend
from qewton.equations import BatchMode, Discretization, GridSpacing, TaskKind
from qewton.fingerprint.approaches.approach import Approach, Family
from qewton.fingerprint.approaches.conditions import (
    AllOf,
    AtLeast,
    AtMost,
    Has,
    Higher,
    Is,
    Lower,
    OneOf,
    Excludes,
    When,
)
from qewton.fingerprint.features import (
    DataFeature,
    EquationFeature,
    GeometryFeature,
    TaskFeature,
)
from qewton.fingerprint.measures import (
    FourierFeature,
    ManifoldFeature,
    MappingFeature,
    PodFeature,
    Regularity,
)

# Conditions shared by several approaches.
HAS_EQUATIONS = (Is(TaskFeature.EQUATIONS, True), Has(EquationFeature.CONSTRAINTS))
NO_INEQUALITIES = Is(EquationFeature.INEQUALITIES, False)
LOCAL = Is(EquationFeature.NONLOCAL, False)
ALL_CONDITIONS = Is(EquationFeature.CONDITIONS_MISSING, 0)
VARYING_INPUTS = AtLeast(TaskFeature.VARYING, 1)
# The varying inputs leave the matrix of a discretization unchanged: they enter the
# source only, not the operator or the geometry, so one factorization serves every
# instance.
SAME_MATRIX = tuple(
    Excludes(EquationFeature.BATCH_MODES, mode)
    for mode in (
        BatchMode.OPERATOR_AFFINE,
        BatchMode.OPERATOR_NONLINEAR,
        BatchMode.GEOMETRY,
    )
)
IN_3D = AtLeast(GeometryFeature.DIM, 3)


class FiniteElements(Approach):
    """A mesh-based solve of the weak form, once per instance. It takes no data of
    the unknowns, so observations or output samples are left unused. Over many
    instances it is cheap while the matrix stays the same (one factorization for
    all); varying inputs in the operator need a new factorization per instance,
    which counts twice in 3D, where factorizations are costly."""

    title = "Finite elements"
    family = Family.CLASSICAL
    component = FEMBackend
    requires = HAS_EQUATIONS + (AtMost(GeometryFeature.DIM, 3),)
    prefers = (
        AtMost(TaskFeature.OBSERVED, 0, weight=3),
        AllOf(SAME_MATRIX, weight=2),
        When(AllOf(SAME_MATRIX), IN_3D, weight=2),
        Is(EquationFeature.LINEAR, True),
        LOCAL,
        NO_INEQUALITIES,
        ALL_CONDITIONS,
        AtMost(EquationFeature.SPACE_ORDER, 2),
    )


class PinnWithFcn(Approach):
    """A fully connected network trained on the residuals of the equations, for one
    instance; observations enter as a data misfit. Varying inputs or samples per
    instance mean training it again for each instance, so it prefers the tasks with
    one instance: a forward solve or an inverse problem."""

    title = "PINN with a fully connected network"
    family = Family.PHYSICS_INFORMED
    component = FCN
    requires = HAS_EQUATIONS
    prefers = (
        OneOf(TaskFeature.KIND, (TaskKind.FORWARD, TaskKind.INVERSE), weight=3),
        NO_INEQUALITIES,
        LOCAL,
        ALL_CONDITIONS,
        AtMost(EquationFeature.SPACE_ORDER, 4),
    )


class DataDrivenDeepOnet(Approach):
    """A DeepONet learned from samples: a branch net over the inputs, a trunk net over
    the coordinates of the output points."""

    title = "DeepONet from data"
    family = Family.OPERATOR_LEARNING
    component = FCNDeepONet
    requires = (
        Is(TaskFeature.KIND, TaskKind.LEARNED_MAPPING),
        Is(DataFeature.OUTPUTS_FIELD, True),
    )
    prefers = (
        Higher(DataFeature.SAMPLES, good=1000, bad=100),
        Is(DataFeature.POINTS_FIXED, True),
        Is(DataFeature.POINTS_PLACED, True),
        Is(TaskFeature.NOISY, False),
    )


class PhysicsInformedDeepOnet(Approach):
    """A DeepONet over varying inputs, trained on the residuals of the equations and
    on samples where there are some."""

    title = "Physics-informed DeepONet"
    family = Family.PHYSICS_INFORMED_OPERATOR
    component = FCNDeepONet
    requires = HAS_EQUATIONS + (VARYING_INPUTS,)
    prefers = (
        NO_INEQUALITIES,
        LOCAL,
        ALL_CONDITIONS,
        AtMost(EquationFeature.SPACE_ORDER, 4),
        Is(GeometryFeature.VARIES, False),
    )


class PCANetApproach(Approach):
    """PCA-Net: the principal components of the input and of the output fields over
    the samples, and a fully connected network from the input coefficients to the
    output coefficients.

    PCA needs the same points in every sample. It works best when few modes hold
    the fields: a low POD rank share, which reads the same in any dimension and at
    any resolution, so a 1D field with 30 of 64 possible modes counts as poorly
    compressible and a 2D field with 30 of 1999 as well compressible. Outputs on a
    curved set (transport, moving fronts) need many more modes than parameters, so
    they count against it. A map between the coefficients that is nearly linear
    helps too. Without a data analysis these preferences are not known and add
    nothing.
    """

    title = "PCA Network"
    family = Family.OPERATOR_LEARNING
    component = PCANet
    requires = (
        Is(TaskFeature.KIND, TaskKind.LEARNED_MAPPING),
        Is(DataFeature.INPUTS_FIELD, True),
        Is(DataFeature.OUTPUTS_FIELD, True),
        Is(DataFeature.POINTS_FIXED, True),
    )
    prefers = (
        Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.05, bad=0.5, weight=3),
        Lower(PodFeature.INPUTS_RANK_SHARE, good=0.05, bad=0.5, weight=2),
        Is(ManifoldFeature.OUTPUTS_CURVED, False, weight=2),
        Higher(MappingFeature.LINEAR_SCORE, good=0.9, bad=0.3),
        Higher(DataFeature.SAMPLES, good=500, bad=50),
    )


class FNOApproach(Approach):
    """Fourier Neural Operator: a neural network that learns mappings between functions
    by operating in the Fourier domain. It is particularly effective for problems
    with periodic or non-smooth fields."""

    title = "FNO"
    family = Family.OPERATOR_LEARNING
    component = FNO
    requires = (
        Is(TaskFeature.KIND, TaskKind.LEARNED_MAPPING),
        Is(DataFeature.INPUTS_FIELD, True),
        Is(DataFeature.OUTPUTS_FIELD, True),
        Excludes(
            DataFeature.INPUTS_DISCRETIZATIONS, Discretization.POINTS
        ),  # FFT needs grids
        Excludes(DataFeature.OUTPUTS_DISCRETIZATIONS, Discretization.POINTS),
        Is(DataFeature.POINTS_FIXED, True),  # one grid size per batch
        OneOf(DataFeature.GRIDS_SPACING, (GridSpacing.EVEN, GridSpacing.UNKNOWN)),
    )
    prefers = (
        OneOf(
            FourierFeature.OUTPUTS_REGULARITY,
            (Regularity.SMOOTH, Regularity.KINKS, Regularity.ROUGH),
            weight=2,
        ),
        Lower(FourierFeature.OUTPUTS_MODE_SHARE, good=0.1, bad=0.5, weight=2),
        Lower(FourierFeature.INPUTS_MODE_SHARE, good=0.1, bad=0.5),
        Is(FourierFeature.OUTPUTS_PERIODIC, True, weight=0.5),
        Is(ManifoldFeature.OUTPUTS_CURVED, True),
        Is(DataFeature.GRIDS_SPACING, GridSpacing.EVEN),
        Higher(DataFeature.SAMPLES, good=1000, bad=100),
    )
