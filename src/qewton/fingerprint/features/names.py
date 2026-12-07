"""The names of the features: one enum per group, each member documented.

A member is defined by its dotted path "<group>.<name>", the `FeatureKind` of its
value, a description and, for categories, the values it can take:

    SAMPLES = "data.samples", INT, "Number of samples."
    KIND = "task.kind", CATEGORY, "What the task asks.", TaskKind

Code refers to features by member (`TaskFeature.KIND`); a stored fingerprint keeps
the path. `DataFeature.SAMPLES.describe()` explains one feature,
`DataFeature.catalog()` a group and `FeatureName.catalog()` every feature.

A new group of features is a new subclass of `FeatureName` whose paths share the
group prefix; an extractor lists the members it produces.
"""

from __future__ import annotations

import textwrap
from enum import Enum

from qewton.equations.analysis.classification.conditions import ConditionKind
from qewton.equations.analysis.classification.equations import PdeType
from qewton.equations.analysis.structure.batching import BatchMode
from qewton.equations.analysis.training import TrainingMode
from qewton.equations.model.axes import Discretization, GridSpacing
from qewton.equations.model.task import TaskKind
from qewton.fingerprint.features.domains import DomainKind, Regularity
from qewton.fingerprint.features.feature import Feature, FeatureKind

BOOL, INT, FLOAT, CATEGORY, CATEGORIES = (
    FeatureKind.BOOL,
    FeatureKind.INT,
    FeatureKind.FLOAT,
    FeatureKind.CATEGORY,
    FeatureKind.CATEGORIES,
)

Choices = type[Enum] | tuple[str, ...] | None


class FeatureName(str, Enum):
    """Base of the enums of feature names. The value is the dotted path; `kind`,
    `description` and `choices` say what a feature holds."""

    kind: FeatureKind
    description: str
    values: Choices

    def __new__(
        cls,
        path: str,
        kind: FeatureKind,
        description: str,
        values: Choices = None,
    ):
        if not isinstance(kind, FeatureKind) or not description:
            raise TypeError(
                f"The feature {path!r} needs a FeatureKind and a description."
            )
        member = str.__new__(cls, path)
        member._value_ = path
        member.kind = kind
        member.description = description
        member.values = values
        return member

    @property
    def group(self) -> str:
        """The first part of the path, e.g. "task"."""
        return self.value.split(".", 1)[0]

    @property
    def choices(self) -> tuple[str, ...]:
        """The values a category feature can take, as features store them; empty if
        they are not listed."""
        if self.values is None:
            return ()
        return tuple(str(Feature.normalize(v)) for v in self.values)

    def describe(self) -> str:
        """The path, kind and description of the feature, and its choices."""
        text = f"{self.value} ({self.kind.value}): {self.description}"
        if self.choices:
            text += " Values: " + ", ".join(repr(c) for c in self.choices) + "."
        return textwrap.fill(text, width=88, subsequent_indent="    ")

    @classmethod
    def catalog(cls) -> str:
        """Every feature of this group, or of every group if called on
        `FeatureName` itself."""
        groups = cls.__subclasses__() if cls is FeatureName else [cls]
        parts = []
        for group in groups:
            doc = (group.__doc__ or "").strip().split("\n\n", maxsplit=1)[0]
            title = textwrap.fill(f"{group.__name__}: {' '.join(doc.split())}", 88)
            lines = [title] + [
                textwrap.indent(member.describe(), "  ")  # type: ignore[attr-defined]
                for member in group
            ]
            parts.append("\n".join(lines))
        return "\n\n".join(parts)

    def __str__(self) -> str:
        return self.value


class TaskFeature(FeatureName):
    """What is asked of the problem (`TaskFeatures`); every task has these."""

    KIND = (
        "task.kind",
        CATEGORY,
        "What the task asks for: a learned mapping (made by `learn`), an inverse "
        "problem (an unknown has observations), a parameter sweep (something "
        "varies) or a forward solve (none of these).",
        TaskKind,
    )
    EQUATIONS = (
        "task.equations",
        BOOL,
        "Whether the problem has constraints; false when learning from data alone.",
    )
    TIME_DEPENDENT = (
        "task.time_dependent",
        BOOL,
        "Whether the problem has a TimeVariable.",
    )
    UNKNOWNS = "task.unknowns", INT, "The number of unknown functions."
    VARYING = (
        "task.varying",
        INT,
        "The number of varying functions: inputs with one value per instance "
        "(the inputs of a learned mapping included).",
    )
    VARYING_SETS = (
        "task.varying_sets",
        INT,
        "The number of sets listed as varying, e.g. a mesh per instance.",
    )
    OBSERVED = (
        "task.observed",
        INT,
        "The number of unknowns with data (observations or output samples).",
    )
    NOISY = "task.noisy", BOOL, "Whether the data of any function is marked noisy."
    TRAINING_MODES = (
        "task.training_modes",
        CATEGORIES,
        "How the unknowns can be trained: physics informed (no data), data driven "
        "(data where the unknown is defined) or hybrid (data on a part only).",
        TrainingMode,
    )


class EquationFeature(FeatureName):
    """The type and structure of the equations (`EquationFeatures`); only for tasks
    with equations that can be classified."""

    CONSTRAINTS = (
        "equations.constraints",
        INT,
        "The number of constraints after normalization.",
    )
    PDE_TYPES = (
        "equations.pde_types",
        CATEGORIES,
        "The types of the coupled blocks of bulk equations.",
        PdeType,
    )
    BLOCKS = (
        "equations.blocks",
        INT,
        "The number of strongly coupled blocks that hold a bulk equation.",
    )
    COUPLED = (
        "equations.coupled",
        BOOL,
        "Whether a block couples several unknowns (a system, not single equations).",
    )
    LINEAR = (
        "equations.linear",
        BOOL,
        "Whether every unknown enters linearly.",
    )
    SPACE_ORDER = (
        "equations.space_order",
        INT,
        "The highest space derivative of an unknown in a bulk equation.",
    )
    TIME_ORDER = (
        "equations.time_order",
        INT,
        "The highest time derivative of an unknown in a bulk equation; 0 if "
        "stationary.",
    )
    NONLOCAL = (
        "equations.nonlocal",
        BOOL,
        "Whether a bulk equation integrates or shifts an unknown (integral "
        "operators, delays).",
    )
    INEQUALITIES = (
        "equations.inequalities",
        BOOL,
        "Whether there are inequalities or complementarities.",
    )
    COMPLEMENTARITY = (
        "equations.complementarity",
        BOOL,
        "Whether there are complementarities (obstacles, contact).",
    )
    CONDITIONS = (
        "equations.conditions",
        INT,
        "The number of constraints that are not bulk equations (boundary, "
        "initial, interface and global conditions).",
    )
    CONDITION_KINDS = (
        "equations.condition_kinds",
        CATEGORIES,
        "The kinds of the conditions.",
        ConditionKind,
    )
    CONDITIONS_MISSING = (
        "equations.conditions_missing",
        INT,
        "Conditions needed but not given, summed over the unknowns; 0 if complete.",
    )
    FUNCTION_SPACES = (
        "equations.function_spaces",
        CATEGORIES,
        "The first-guess function spaces of the unknowns: L2, H1, H2, ..., "
        "H(div), H(curl).",
    )
    MAX_SPACE = (
        "equations.max_space",
        CATEGORY,
        'The strongest of these spaces, e.g. "H2"; "none" without unknowns.',
    )
    BATCH_MODES = (
        "equations.batch_modes",
        CATEGORIES,
        "How the varying functions enter the equations; empty if nothing varies.",
        BatchMode,
    )


class GeometryFeature(FeatureName):
    """The sets the functions live on (`GeometryFeatures`); every task has these,
    except `points.max`."""

    DIM = (
        "geometry.dim",
        INT,
        "The spatial dimension: the summed dims of the coordinates other than time.",
    )
    DOMAINS = (
        "geometry.domains",
        INT,
        "The number of spatial domains (time intervals are not counted).",
    )
    BOUNDARY_PARTS = (
        "geometry.boundary_parts",
        INT,
        "The number of named parts of boundaries.",
    )
    SUBDOMAINS = (
        "geometry.subdomains",
        INT,
        "The number of named parts of domains.",
    )
    INTERFACES = "geometry.interfaces", INT, "The number of interfaces."
    PERIODIC = (
        "geometry.periodic",
        BOOL,
        "Whether the problem declares periodic sets.",
    )
    DISCRETIZATIONS = (
        "geometry.discretizations",
        CATEGORIES,
        "How the spatial domains are given: symbolic (no geometry), a continuous "
        "geometry, or a grid, mesh or point cloud.",
        DomainKind,
    )
    POINTS_MAX = (
        "geometry.points.max",
        INT,
        "The most points of a discrete domain; absent if no domain is discrete.",
    )
    VARIES = (
        "geometry.varies",
        BOOL,
        "Whether a set varies per instance (or derives from one that does).",
    )


class DataFeature(FeatureName):
    """How much data there is and how it is laid out (`DataLayoutFeatures`); only for
    tasks with samples. The inputs are the varying functions and the outputs the
    unknowns with data; for `learn`, the inputs and outputs of the learned mapping.
    A field is a function sampled at several points per sample (a grid or points),
    as opposed to one value per sample, such as a parameter."""

    SAMPLES = (
        "data.samples",
        INT,
        "The number of samples: if the inputs and outputs pair up, the instances "
        "they pair up over, one per combination of indices along the batch axes "
        "of the outputs (outputs along batch axes of 4 and 3 instances give 12; "
        "for `learn` with one batch axis, the number all functions share); "
        "otherwise the fewest of any sampled function.",
    )
    BYTES = (
        "data.bytes",
        INT,
        "The size of all samples in bytes, estimated if not every shape is known; "
        "absent if a backend cannot measure its data.",
    )
    IN_MEMORY = (
        "data.in_memory",
        BOOL,
        "Whether all data is in memory; false if some is read on access (memory "
        "maps, lazy datasets, files).",
    )
    SHAPES_COMPLETE = (
        "data.shapes_complete",
        BOOL,
        "Whether the shape of every sample is known; false if only some samples of "
        "a lazy sequence were probed.",
    )
    INPUTS_DISCRETIZATIONS = (
        "data.inputs.discretizations",
        CATEGORIES,
        "How one sample of each input is laid out.",
        Discretization,
    )
    INPUTS_FIELD = (
        "data.inputs.field",
        BOOL,
        "Whether an input is a field (a grid or points), not one value per sample.",
    )
    OUTPUTS_DISCRETIZATIONS = (
        "data.outputs.discretizations",
        CATEGORIES,
        "How one sample of each output is laid out.",
        Discretization,
    )
    OUTPUTS_FIELD = (
        "data.outputs.field",
        BOOL,
        "Whether an output is a field (a grid or points), not one value per sample.",
    )
    POINTS_FIXED = (
        "data.points.fixed",
        BOOL,
        "Whether every field has the same number of points in every sample (one "
        "discretization for all samples); absent without fields.",
    )
    POINTS_PLACED = (
        "data.points.placed",
        BOOL,
        "Whether the positions of the points of every field are known: from a "
        "geometry (`on=`), or as a grid; absent without fields.",
    )
    POINTS_MIN = (
        "data.points.min",
        INT,
        "The fewest points in a sample of a field; absent without fields.",
    )
    POINTS_MAX = (
        "data.points.max",
        INT,
        "The most points in a sample of a field; absent without fields.",
    )
    GRIDS_SPACING = (
        "data.grids.spacing",
        CATEGORY,
        "How the points of the grids of the fields are spaced: even if every grid "
        "axis of every field on a grid has equal steps (from its geometry), uneven "
        "if one has not, unknown if a grid has no geometry and its points are its "
        "array indices. Absent without fields on grids.",
        GridSpacing,
    )


class ValueFeature(FeatureName):
    """The values of the sampled functions (`ValueRanges`); only with a data
    analysis (`DataAnalysis`), measured on the drawn samples."""

    FINITE = (
        "values.finite",
        BOOL,
        "Whether every drawn value is finite (no NaN or infinity); the other "
        "measures leave out functions that are not.",
    )
    CONSTANT = (
        "values.constant",
        INT,
        "The number of sampled functions that are the same in every drawn sample; a "
        "constant input carries no information. Only functions with two or more "
        "drawn samples count.",
    )
    SCALE_RATIO = (
        "values.scale_ratio",
        FLOAT,
        "The largest standard deviation of a component of the sampled functions "
        "over the smallest (over samples and points, constant components left "
        "out); a large ratio calls for normalizing each one.",
    )


class PodFeature(FeatureName):
    """The POD spectrum of the sampled fields (`PodSpectrum`): how many principal
    components across the drawn samples hold 99 % of the variance of a field. Few
    modes favour PCA-Net and other linear reductions. The rank share compares them
    with the most there could be, so it reads the same in any dimension and at any
    resolution. Only fields with the same points in every sample count; absent for a
    side without one."""

    INPUTS_MODES = (
        "pod.inputs.modes",
        INT,
        "The most POD modes any input field needs for 99 % of its variance.",
    )
    INPUTS_RANK_SHARE = (
        "pod.inputs.rank_share",
        FLOAT,
        "The largest share of its possible rank that an input field needs for 99 % "
        "of its variance: its modes over min(drawn samples - 1, values per sample). "
        "Near 0 for a field of low rank, 1 if no low rank shows.",
    )
    INPUTS_RESOLVED = (
        "pod.inputs.resolved",
        BOOL,
        "Whether the drawn samples resolve the input modes: at least twice as many "
        "samples as modes for every input field. If not, the count is a lower "
        "bound and more samples are needed to tell.",
    )
    OUTPUTS_MODES = (
        "pod.outputs.modes",
        INT,
        "The most POD modes any output field needs for 99 % of its variance.",
    )
    OUTPUTS_RANK_SHARE = (
        "pod.outputs.rank_share",
        FLOAT,
        "The largest share of its possible rank that an output field needs for 99 % "
        "of its variance (see `pod.inputs.rank_share`).",
    )
    OUTPUTS_RESOLVED = (
        "pod.outputs.resolved",
        BOOL,
        "Whether the drawn samples resolve the output modes: at least twice as many "
        "samples as modes for every output field.",
    )


class FourierFeature(FeatureName):
    """The Fourier spectrum of the sampled fields on grids (`FourierSpectrum`), with
    the mean of each sample removed; meshes and point clouds are not measured.
    Absent for a side without a field on a grid of the same size in every
    sample.

    The decay and regularity are read from the spectrum of the fields times a
    window that vanishes smoothly at the ends of each grid axis, so they tell how
    smooth a field is inside the grid, whether or not it continues periodically
    (`periodic` tells that)."""

    INPUTS_MODES = (
        "fourier.inputs.modes",
        INT,
        "The most Fourier modes per grid axis any input field needs for 99 % of its "
        "energy; a guide for the modes of an FNO.",
    )
    INPUTS_MODE_SHARE = (
        "fourier.inputs.mode_share",
        FLOAT,
        "The largest share of the wavenumbers a grid axis resolves (N // 2 + 1 for "
        "N points) that an input field needs for 99 % of its energy; near 0 for a "
        "smooth field on a fine grid, the same in any dimension.",
    )
    INPUTS_TAIL = (
        "fourier.inputs.tail",
        FLOAT,
        "The largest share of the energy of an input field, over its grid axes, at "
        "wavenumbers above half the highest the grid resolves; near 0 for smooth, "
        "well resolved fields.",
    )
    INPUTS_PERIODIC = (
        "fourier.inputs.periodic",
        BOOL,
        "Whether every input field continues periodically along every grid axis: "
        "the jump from its last to its first value is at most three times its mean "
        "step between neighbours.",
    )
    INPUTS_DECAY = (
        "fourier.inputs.decay",
        FLOAT,
        "The smallest exponent p of a decay E ~ k^-p of the energy of an input "
        "field along a grid axis, fitted over the wavenumbers from 1/8 to 1/2 of "
        "the highest where the energy is above 1e-10 of the total: about 2 for "
        "jumps, 4 for kinks, 0 for noise. Absent if every spectrum falls below "
        "that there (smooth and resolved).",
    )
    INPUTS_REGULARITY = (
        "fourier.inputs.regularity",
        CATEGORY,
        "How smooth the roughest input field is, from its decay (see "
        "`Regularity`): an FNO or a spectral method suits smooth fields, while "
        "jumps call for local methods or many modes.",
        Regularity,
    )
    OUTPUTS_MODES = (
        "fourier.outputs.modes",
        INT,
        "The most Fourier modes per grid axis any output field needs for 99 % of "
        "its energy.",
    )
    OUTPUTS_MODE_SHARE = (
        "fourier.outputs.mode_share",
        FLOAT,
        "The largest share of the wavenumbers a grid axis resolves that an output "
        "field needs for 99 % of its energy.",
    )
    OUTPUTS_TAIL = (
        "fourier.outputs.tail",
        FLOAT,
        "The largest share of the energy of an output field, over its grid axes, at "
        "wavenumbers above half the highest the grid resolves.",
    )
    OUTPUTS_PERIODIC = (
        "fourier.outputs.periodic",
        BOOL,
        "Whether every output field continues periodically along every grid axis.",
    )
    OUTPUTS_DECAY = (
        "fourier.outputs.decay",
        FLOAT,
        "The smallest exponent p of a decay E ~ k^-p of the energy of an output "
        "field, as for the inputs.",
    )
    OUTPUTS_REGULARITY = (
        "fourier.outputs.regularity",
        CATEGORY,
        "How smooth the roughest output field is, from its decay.",
        Regularity,
    )


class CorrelationFeature(FeatureName):
    """Over which distance the values of the sampled fields go together
    (`CorrelationLength`), from the correlation between the values at two points
    across the samples; for fields with the same points in every sample whose
    positions are known (a grid, or a geometry: grids, meshes and point clouds
    alike). Distances are measured with every coordinate scaled so that the longest
    side of its points spans 1. Absent for a side without such a field."""

    INPUTS_LENGTH = (
        "correlation.inputs.length",
        FLOAT,
        "The shortest correlation length of an input field: the distance at which "
        "the correlation between the values at two points falls below 1/e, as a "
        "share of the extent of the points; 1 if it does not fall that far.",
    )
    INPUTS_RESOLUTION = (
        "correlation.inputs.resolution",
        FLOAT,
        "The fewest points per correlation length along a line through an input "
        "field: below about 4 the points do not resolve its structure.",
    )
    OUTPUTS_LENGTH = (
        "correlation.outputs.length",
        FLOAT,
        "The shortest correlation length of an output field.",
    )
    OUTPUTS_RESOLUTION = (
        "correlation.outputs.resolution",
        FLOAT,
        "The fewest points per correlation length along a line through an output "
        "field.",
    )


class ManifoldFeature(FeatureName):
    """The dimension of the set the samples of each function lie on
    (`IntrinsicDimension`), from the distances of each sample to its two nearest
    neighbours (TwoNN), compared with the principal components a linear reduction
    needs. Absent for a side without a function of ten or more drawn samples with
    the same points in each."""

    INPUTS_DIMENSION = (
        "manifold.inputs.dimension",
        FLOAT,
        "The largest intrinsic dimension of the samples of an input: about the "
        "number of parameters that make the samples, whatever the number of "
        "points.",
    )
    INPUTS_CURVED = (
        "manifold.inputs.curved",
        BOOL,
        "Whether the samples of an input lie on a curved set: they need more than "
        "twice as many principal components for 99 % of their variance as their "
        "intrinsic dimension, plus one. Moving fronts and transport do this; a "
        "linear reduction (PCA) then needs many modes, a nonlinear one fewer.",
    )
    OUTPUTS_DIMENSION = (
        "manifold.outputs.dimension",
        FLOAT,
        "The largest intrinsic dimension of the samples of an output.",
    )
    OUTPUTS_CURVED = (
        "manifold.outputs.curved",
        BOOL,
        "Whether the samples of an output lie on a curved set, as for the inputs.",
    )


class NoiseFeature(FeatureName):
    """An estimate of the noise in the sampled fields on grids (`NoiseLevel`), from
    differences between neighbours; absent for a side without a field on a grid."""

    INPUTS_LEVEL = (
        "noise.inputs.level",
        FLOAT,
        "The noise of the noisiest input field relative to its variation: the "
        "standard deviation estimated from differences of order 1 to 4 along its "
        "grid axes, the smallest estimate, over the standard deviation of the "
        "field. An upper bound, as roughness of the field counts as noise.",
    )
    OUTPUTS_LEVEL = (
        "noise.outputs.level",
        FLOAT,
        "The noise of the noisiest output field relative to its variation, "
        "estimated in the same way.",
    )


class MappingFeature(FeatureName):
    """How well the outputs follow from the inputs on held-out samples (`Linearity`,
    `LearningCurve`); only if the samples of inputs and outputs pair up: every
    output varies along the same batch axes, and every input along one of them
    (see `Pairing`)."""

    LINEAR_SCORE = (
        "mapping.linear_score",
        FLOAT,
        "The share of the variance of the outputs that a linear map from the inputs "
        "explains on held-out samples (R² of a cross-validated ridge regression; 0 "
        "if no better than the mean); near 1 for a linear operator.",
    )
    KERNEL_SCORE = (
        "mapping.kernel_score",
        FLOAT,
        "The same share for a nonlinear fit (ridge regression with a Gaussian "
        "kernel); well above the linear score for a nonlinear mapping.",
    )
    GAIN = (
        "mapping.gain",
        FLOAT,
        "How much the held-out score of the better fit (linear or Gaussian kernel) "
        "rises when its training samples double, from half to all of them; clearly "
        "above 0 (say 0.01) means more samples would still help.",
    )


class AnalysisFeature(FeatureName):
    """How a data analysis (`DataAnalysis`) ran: on how many samples, with which
    backend, and which measures ran or were skipped; these come last."""

    SAMPLES = (
        "analysis.samples",
        INT,
        "The number of samples the measures used, at most the number asked for: "
        "the drawn instances if inputs and outputs pair up (an index per batch axis "
        "the outputs vary along), else the fewest drawn of any sampled function.",
    )
    BACKEND = (
        "analysis.backend",
        CATEGORY,
        'The computing backend of the measures, e.g. "NumPyBackend".',
    )
    MEASURES = (
        "analysis.measures",
        CATEGORIES,
        "The measures that ran, by class name.",
    )
    SKIPPED = (
        "analysis.skipped",
        CATEGORIES,
        "The measures that could not run, by class name; the reasons are in `why`.",
    )
