"""The built-in approaches.

Each approach states what it needs (`requires`) and when it works well (`prefers`)
as conditions on features. A preference has a weight: 1 for a minor point, 2 for an
important one, 3 for a strong one. The networks also suggest first `settings` for
their parameters. To add an approach, subclass `Approach` in any module that is
imported; see the README.
"""

from __future__ import annotations

from enum import Enum
from math import inf
from typing import ClassVar

from qewton.algorithms import FCN, FCNDeepONet, PCANet, FNO
from qewton.algorithms.building_blocks import Tanh
from qewton.backends import FEMBackend
from qewton.equations import BatchMode, Discretization, GridSpacing, TaskKind
from qewton.fingerprint.approaches.approach import Approach, Family, Setting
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
    Feature,
    Fingerprint,
    GeometryFeature,
    TaskFeature,
)
from qewton.fingerprint.measures import (
    FourierFeature,
    ManifoldFeature,
    MappingFeature,
    PodFeature,
    Regularity,
    ValueFeature,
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
# The ways varying inputs enter linear equations that keep the solution linear in
# them, as `equations.batch_modes` holds them.
LINEAR_INPUTS = frozenset(Feature.normalize({BatchMode.SOURCE_ONLY, BatchMode.UNUSED}))


class Nonlinearity(Enum):
    """How far the map from the inputs to the outputs is from linear; a more
    nonlinear map needs a larger network. In order from the most linear; `least` is
    the held-out R² of a linear fit (`mapping.linear_score`) a level needs."""

    least: float

    LINEAR = "linear", 0.99
    WEAK = "weakly nonlinear", 0.9
    MODERATE = "moderately nonlinear", 0.5
    STRONG = "strongly nonlinear", -inf

    def __new__(cls, value: str, least: float):
        member = object.__new__(cls)
        member._value_ = value
        member.least = least
        return member

    @classmethod
    def of(cls, fingerprint: Fingerprint) -> tuple[Nonlinearity, str]:
        """The nonlinearity of the map and why: from the linear fit of a data
        analysis; else linear for linear equations with every varying input in
        `LINEAR_INPUTS`; else MODERATE, a middle guess."""
        score = fingerprint.get(MappingFeature.LINEAR_SCORE)
        if score is not None:
            level = next(n for n in cls if score >= n.least)
            return level, f"{level.value}: a linear fit reaches R² {score:.2f}"
        modes = fingerprint.get(EquationFeature.BATCH_MODES)
        if (
            fingerprint.get(EquationFeature.LINEAR)
            and modes
            and set(modes) <= LINEAR_INPUTS
        ):
            return cls.LINEAR, "linear: linear equations, the inputs in the source only"
        return cls.MODERATE, f"{MappingFeature.LINEAR_SCORE} is not known, a guess"


def power_of_two(n: int, least: int, most: int) -> int:
    """The smallest power of two of at least `n`, within `least` and `most`."""
    return min(max(1 << (n - 1).bit_length(), least), most)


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

    # The hidden layers for linear and for nonlinear equations.
    LAYERS_LINEAR: ClassVar[int] = 4
    LAYERS_NONLINEAR: ClassVar[int] = 6
    # The hidden neurons per input coordinate (space and time).
    NEURONS_PER_INPUT: ClassVar[int] = 32
    # The collocation points along each coordinate of a set, and the most for one
    # equation or condition (resampled during training).
    POINTS_PER_AXIS: ClassVar[int] = 100
    POINTS_MOST: ClassVar[int] = 100_000

    @classmethod
    def settings(cls, fingerprint: Fingerprint) -> tuple[Setting, ...]:
        inputs = fingerprint[GeometryFeature.DIM] + int(
            fingerprint[TaskFeature.TIME_DEPENDENT]
        )
        order = fingerprint.get(EquationFeature.SPACE_ORDER)
        smooth = (
            f"smooth, so its derivatives up to order {order} do not vanish"
            if order
            else "smooth, so its derivatives do not vanish"
        )
        linear = fingerprint.get(EquationFeature.LINEAR)
        return (
            Setting("activation", Tanh, smooth),
            Setting(
                "n_hidden_layers",
                cls.LAYERS_LINEAR if linear else cls.LAYERS_NONLINEAR,
                "linear equations" if linear else "nonlinear equations",
            ),
            Setting(
                "hidden_neurons",
                cls.NEURONS_PER_INPUT * inputs,
                f"{cls.NEURONS_PER_INPUT} per input coordinate, {inputs} of them",
            ),
            cls._points("points per bulk equation", inputs),
            cls._points("points per condition", inputs - 1),
        )

    @classmethod
    def _points(cls, name: str, dim: int) -> Setting:
        """The collocation points on a set of `dim` coordinates: POINTS_PER_AXIS
        along each, at most POINTS_MOST; one on a point."""
        if dim == 0:
            return Setting(name, 1, "a point")
        points = cls.POINTS_PER_AXIS**dim
        why = f"{cls.POINTS_PER_AXIS} along each of {dim} coordinates"
        if points > cls.POINTS_MOST:
            points, why = cls.POINTS_MOST, f"{why}, capped; resample them in training"
        return Setting(name, points, why)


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

    # The hidden layers of the network between the coefficients, by nonlinearity.
    LAYERS: ClassVar[dict[Nonlinearity, int]] = {
        Nonlinearity.LINEAR: 1,
        Nonlinearity.WEAK: 2,
        Nonlinearity.MODERATE: 3,
        Nonlinearity.STRONG: 4,
    }
    # The output modes per mode the POD needs for its level of the variance: the
    # error of the output is at least what its modes leave out.
    OUTPUT_MODES_FACTOR: ClassVar[int] = 2
    # The hidden neurons per coefficient, as a power of two within NEURONS.
    NEURONS_PER_MODE: ClassVar[int] = 4
    NEURONS: ClassVar[tuple[int, int]] = (32, 512)
    # The ratio of the scales of the components above which to normalize them.
    SCALE_RATIO_MOST: ClassVar[float] = 10.0

    @classmethod
    def settings(cls, fingerprint: Fingerprint) -> tuple[Setting, ...]:
        nonlinearity, why = Nonlinearity.of(fingerprint)
        inputs = cls._input_modes(fingerprint)
        outputs = cls._output_modes(fingerprint)
        return (
            inputs,
            outputs,
            Setting("fcn_hidden_layers", cls.LAYERS[nonlinearity], why),
            cls._neurons(inputs, outputs),
            cls._normalize(fingerprint),
        )

    @classmethod
    def _input_modes(cls, fingerprint: Fingerprint) -> Setting:
        """The input modes: those the POD of the inputs needs."""
        modes = fingerprint.get(PodFeature.INPUTS_MODES)
        if modes is None:
            return Setting.unknown("pca_n_input", PodFeature.INPUTS_MODES)
        return Setting("pca_n_input", modes, f"{PodFeature.INPUTS_MODES} = {modes}")

    @classmethod
    def _output_modes(cls, fingerprint: Fingerprint) -> Setting:
        """The output modes: OUTPUT_MODES_FACTOR times those the POD of the
        outputs needs, at most one per sample."""
        modes = fingerprint.get(PodFeature.OUTPUTS_MODES)
        if modes is None:
            return Setting.unknown("pca_n_output", PodFeature.OUTPUTS_MODES)
        wanted = cls.OUTPUT_MODES_FACTOR * modes
        why = f"{cls.OUTPUT_MODES_FACTOR} x {PodFeature.OUTPUTS_MODES} = {modes}"
        samples = fingerprint.get(DataFeature.SAMPLES, inf)
        if wanted > samples:
            wanted, why = samples, f"{why}, at most one per sample"
        return Setting("pca_n_output", wanted, why)

    @classmethod
    def _neurons(cls, inputs: Setting, outputs: Setting) -> Setting:
        """The hidden neurons: NEURONS_PER_MODE per coefficient of the wider side."""
        if inputs.value is None:
            return Setting.unknown("fcn_hidden_neurons", PodFeature.INPUTS_MODES)
        if outputs.value is None:
            return Setting.unknown("fcn_hidden_neurons", PodFeature.OUTPUTS_MODES)
        wider = max(inputs.value, outputs.value)
        return Setting(
            "fcn_hidden_neurons",
            power_of_two(cls.NEURONS_PER_MODE * wider, *cls.NEURONS),
            f"{cls.NEURONS_PER_MODE} per mode of the wider side ({wider}), rounded "
            "up to a power of two",
        )

    @classmethod
    def _normalize(cls, fingerprint: Fingerprint) -> Setting:
        """Whether to normalize the fields: if the scales of their components
        differ by more than SCALE_RATIO_MOST, or are not known."""
        ratio = fingerprint.get(ValueFeature.SCALE_RATIO)
        if ratio is None:
            return Setting(
                "normalize_data", True, f"{ValueFeature.SCALE_RATIO} is not known"
            )
        needed = ratio > cls.SCALE_RATIO_MOST
        return Setting(
            "normalize_data",
            needed,
            f"{ValueFeature.SCALE_RATIO} = {ratio:.3g}, "
            f"{'above' if needed else 'within'} {cls.SCALE_RATIO_MOST:g}",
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

    # The Fourier layers and the hidden channels, by nonlinearity.
    LAYERS: ClassVar[dict[Nonlinearity, int]] = {
        Nonlinearity.LINEAR: 2,
        Nonlinearity.WEAK: 3,
        Nonlinearity.MODERATE: 4,
        Nonlinearity.STRONG: 5,
    }
    CHANNELS: ClassVar[dict[Nonlinearity, int]] = {
        Nonlinearity.LINEAR: 32,
        Nonlinearity.WEAK: 32,
        Nonlinearity.MODERATE: 64,
        Nonlinearity.STRONG: 64,
    }

    @classmethod
    def settings(cls, fingerprint: Fingerprint) -> tuple[Setting, ...]:
        nonlinearity, why = Nonlinearity.of(fingerprint)
        return (
            cls._modes(fingerprint),
            Setting("n_layers", cls.LAYERS[nonlinearity], why),
            Setting("hidden_channels", cls.CHANNELS[nonlinearity], why),
        )

    @classmethod
    def _modes(cls, fingerprint: Fingerprint) -> Setting:
        """The modes per spatial grid axis: the wavenumbers 0 to m - 1 that the
        inputs and the outputs need, counted with both signs as FNO counts them."""
        found = [
            modes
            for name in (FourierFeature.INPUTS_MODES, FourierFeature.OUTPUTS_MODES)
            if (modes := fingerprint.get(name)) is not None
        ]
        if not found:
            return Setting.unknown("n_modes", FourierFeature.OUTPUTS_MODES)
        most = max(found)
        return Setting(
            "n_modes",
            (2 * most,) * fingerprint[GeometryFeature.DIM],
            f"{most} wavenumbers per grid axis, counted with both signs",
        )
