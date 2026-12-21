"""The built-in approaches.

Each approach states what it needs (`requires`) and when it works well (`prefers`)
as conditions on features. A preference has a weight: 1 for a minor point, 2 for an
important one, 3 for a strong one.
"""

from __future__ import annotations

from qewton.algorithms import FCN, FNO, FCNDeepONet, PCANet
from qewton.backends import FEMBackend
from qewton.problems.equations import BatchKind, BatchMode, Linearity
from qewton.problems.fingerprint.approaches.approach import Approach, Family
from qewton.problems.fingerprint.approaches.conditions import (
    AllOf,
    AtLeast,
    AtMost,
    Excludes,
    Higher,
    Is,
    Lower,
    OneOf,
    When,
)
from qewton.problems.fingerprint.extractors import (
    DataFeature,
    Discretization,
    EquationFeature,
    GeometryFeature,
    GridSpacing,
    TaskFeature,
)
from qewton.problems.fingerprint.measures import (
    FourierFeature,
    ManifoldFeature,
    MappingFeature,
    PodFeature,
    Regularity,
)

# Conditions shared by several approaches.
HAS_EQUATIONS = Is(TaskFeature.EQUATIONS, True)
NO_INEQUALITIES = Is(EquationFeature.INEQUALITIES, False)
LOCAL = Is(EquationFeature.NONLOCAL, False)
NO_GAPS = Is(EquationFeature.GAPS, 0)
LINEAR = OneOf(EquationFeature.LINEARITY, (Linearity.LINEAR, Linearity.AFFINE))
VARYING_INPUTS = AtLeast(TaskFeature.VARYING, 1)
# Samples of a map from inputs to outputs: inputs vary with a function of
# coordinates, and the outputs are fields observed per instance.
SAMPLES_OF_A_MAP = (
    Is(TaskFeature.BATCH_KIND, BatchKind.OPERATOR_LEARNING),
    AtLeast(TaskFeature.OBSERVED, 1),
    Is(DataFeature.OUTPUTS_FIELD, True),
)
# The varying inputs leave the matrix of a discretization unchanged: they enter no
# term with an unknown, so one factorization serves every instance.
SAME_MATRIX = (
    Excludes(EquationFeature.BATCH_MODES, BatchMode.OPERATOR_LINEAR),
    Excludes(EquationFeature.BATCH_MODES, BatchMode.OPERATOR_NONLINEAR),
)
IN_3D = AtLeast(GeometryFeature.DIM, 3)


class FiniteElements(Approach):
    """A mesh-based solve of the weak form, once per instance. It takes no data of
    the unknowns, so observations are left unused. Over many instances it is cheap
    while the matrix stays the same; varying inputs in the operator need a new
    factorization per instance, which counts twice in 3D."""

    title = "Finite elements"
    family = Family.CLASSICAL
    component = FEMBackend
    requires = (HAS_EQUATIONS, AtMost(GeometryFeature.DIM, 3))
    prefers = (
        AtMost(TaskFeature.OBSERVED, 0, weight=3),
        AllOf(SAME_MATRIX, weight=2),
        When(AllOf(SAME_MATRIX), IN_3D, weight=2),
        LINEAR,
        LOCAL,
        NO_INEQUALITIES,
        NO_GAPS,
        AtMost(EquationFeature.SPACE_ORDER, 2),
    )


class PinnWithFcn(Approach):
    """A fully connected network trained on the residuals of the equations, for one
    instance; observations enter as a data misfit. Varying inputs mean training it
    again for each instance, so it prefers a single problem: a forward solve or an
    inverse problem."""

    title = "PINN with a fully connected network"
    family = Family.PHYSICS_INFORMED
    component = FCN
    requires = (HAS_EQUATIONS,)
    prefers = (
        Is(TaskFeature.BATCH_KIND, BatchKind.SINGLE, weight=3),
        NO_INEQUALITIES,
        LOCAL,
        NO_GAPS,
        AtMost(EquationFeature.SPACE_ORDER, 4),
    )


class DataDrivenDeepOnet(Approach):
    """A DeepONet learned from samples: a branch net over the inputs, a trunk net
    over the coordinates of the output points."""

    title = "DeepONet from data"
    family = Family.OPERATOR_LEARNING
    component = FCNDeepONet
    requires = SAMPLES_OF_A_MAP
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
    requires = (HAS_EQUATIONS, VARYING_INPUTS)
    prefers = (
        NO_INEQUALITIES,
        LOCAL,
        NO_GAPS,
        AtMost(EquationFeature.SPACE_ORDER, 4),
    )


class PCANetApproach(Approach):
    """PCA-Net: the principal components of the input and of the output fields over
    the samples, and a fully connected network from the input coefficients to the
    output coefficients.

    PCA needs the same points in every sample. It works best when few modes hold
    the fields: a low POD rank share, which reads the same in any dimension and at
    any resolution. Outputs on a curved set (transport, moving fronts) need many
    more modes than parameters, so they count against it. A nearly linear map
    between the coefficients helps too. Without a measurement these preferences are
    not known and add nothing.
    """

    title = "PCA Network"
    family = Family.OPERATOR_LEARNING
    component = PCANet
    requires = SAMPLES_OF_A_MAP + (
        Is(DataFeature.INPUTS_FIELD, True),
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
    """Fourier Neural Operator: layers that act on the Fourier modes of the fields,
    on one even grid size per batch. It works well for smooth fields of few modes,
    and for outputs on a curved set, where PCA needs many modes."""

    title = "FNO"
    family = Family.OPERATOR_LEARNING
    component = FNO
    requires = SAMPLES_OF_A_MAP + (
        Is(DataFeature.INPUTS_FIELD, True),
        Excludes(DataFeature.INPUTS_DISCRETIZATIONS, Discretization.POINTS),
        Excludes(DataFeature.INPUTS_DISCRETIZATIONS, Discretization.MESH),
        Excludes(DataFeature.OUTPUTS_DISCRETIZATIONS, Discretization.POINTS),
        Excludes(DataFeature.OUTPUTS_DISCRETIZATIONS, Discretization.MESH),
        Is(DataFeature.POINTS_FIXED, True),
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
