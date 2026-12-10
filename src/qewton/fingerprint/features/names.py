"""The names of the features: one enum per group, each member documented.

A member is defined by its dotted path "<group>.<name>", the `FeatureKind` of its
value, a description and, for categories, the values it can take:

    SAMPLES = "data.samples", FeatureKind.INT, "Number of samples."
    KIND = "task.kind", FeatureKind.CATEGORY, "What the task asks.", TaskKind

A description may name constants of the extractor that produces the feature, as
`{extractor.LEVEL:.0%}`; they are filled in from the registered extractor, so a
subclass that changes a constant changes the text with it.

Code refers to features by member (`TaskFeature.KIND`); a stored fingerprint keeps
the path. `DataFeature.SAMPLES.describe()` explains one feature,
`DataFeature.catalog()` a group and `FeatureName.catalog()` every feature.

This module holds the groups of the extractors in `features/`; the groups of the
measures are in their measure modules. A new group of features is a new subclass of
`FeatureName` whose paths share the group prefix; an extractor lists the members it
produces.
"""

from __future__ import annotations

import textwrap
from collections.abc import Iterable
from enum import Enum

from qewton.equations import (
    BatchMode,
    ConditionKind,
    Discretization,
    GridSpacing,
    PdeType,
    TaskKind,
    TrainingMode,
)
from qewton.fingerprint.features.domains import DomainKind
from qewton.fingerprint.features.feature import Feature, FeatureError, FeatureKind

Choices = type[Enum] | tuple[object, ...] | None


class FeatureName(str, Enum):
    """Base of the enums of feature names. The value is the dotted path; `kind`,
    `description` and `choices` say what a feature holds.

    `values` are the choices as declared: an enum, a tuple of values (enum members,
    function spaces or strings), or None if any value is allowed. `extractor` is the
    registered extractor that produces the feature, None until one is registered.
    """

    kind: FeatureKind
    template: str
    values: Choices
    extractor: type | None

    def __new__(
        cls,
        path: str,
        kind: FeatureKind,
        description: str,
        values: Choices = None,
    ):
        if not isinstance(kind, FeatureKind) or not description:
            raise FeatureError(
                f"The feature {path!r} needs a FeatureKind and a description, e.g. "
                'NAME = "group.name", FeatureKind.INT, "What it counts."'
            )
        member = str.__new__(cls, path)
        member._value_ = path
        member.kind = kind
        member.template = description
        member.values = values
        member.extractor = None
        return member

    @property
    def group(self) -> str:
        """The first part of the path, e.g. "task"."""
        return Feature.group_of(self.value)

    @property
    def description(self) -> str:
        """What the feature holds, with the constants of its `extractor` filled in.
        Raises FeatureError if the description names constants and no extractor that
        produces the feature is registered."""
        return self.described_by(self.extractor)

    def described_by(self, extractor: type | None) -> str:
        """The description with the constants of `extractor` filled in. Raises
        FeatureError if it names a constant `extractor` does not have."""
        try:
            return self.template.format(extractor=extractor)
        except AttributeError as missing:
            if extractor is None:
                problem = "no registered extractor produces it"
                fix = "register an extractor that produces it"
            else:
                problem = f"{extractor.__name__} lacks it ({missing})"
                fix = f"give {extractor.__name__} that constant"
            raise FeatureError(
                f"The description of {self} names a constant of its extractor, but "
                f"{problem}; {fix}."
            ) from None

    @property
    def choices(self) -> tuple[str, ...]:
        """The values a category feature can take, as features store them; empty if
        they are not listed."""
        if self.values is None:
            return ()
        return tuple(str(Feature.normalize(v)) for v in self.values)

    def check_values(self, values: Iterable[object]) -> None:
        """Raise FeatureError if one of `values`, in the form features store them, is
        not among the choices; any value passes if no choices are listed."""
        if not self.choices:
            return
        unknown = sorted({str(v) for v in values} - set(self.choices))
        if unknown:
            raise FeatureError(
                f"{self} cannot be {', '.join(map(repr, unknown))}; its values are "
                f"{', '.join(map(repr, self.choices))}."
            )

    def feature(self, value: object, why: str = "", extractor: str = "") -> Feature:
        """The feature of this name with `value`, why it holds and the class name of
        the extractor that found it. Raises FeatureError if the value is not of the
        declared kind, or a category is not one of the choices."""
        found = Feature(self.value, value, self.kind, why, extractor)
        self.check_values(self.kind.categories(found.value))
        return found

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
        FeatureKind.CATEGORY,
        "What the task asks for: a learned mapping (made by `learn`, or an unknown "
        "has samples per instance of the varying inputs), an inverse problem (an "
        "unknown has observations, not per instance), a parameter sweep (something "
        "varies) or a forward solve (none of these).",
        TaskKind,
    )
    EQUATIONS = (
        "task.equations",
        FeatureKind.BOOL,
        "Whether the problem has constraints; false when learning from data alone.",
    )
    TIME_DEPENDENT = (
        "task.time_dependent",
        FeatureKind.BOOL,
        "Whether the problem has a TimeVariable.",
    )
    UNKNOWNS = "task.unknowns", FeatureKind.INT, "The number of unknown functions."
    VARYING = (
        "task.varying",
        FeatureKind.INT,
        "The number of varying functions: inputs with one value per instance "
        "(the inputs of a learned mapping included).",
    )
    VARYING_SETS = (
        "task.varying_sets",
        FeatureKind.INT,
        "The number of sets listed as varying, e.g. a mesh per instance.",
    )
    OBSERVED = (
        "task.observed",
        FeatureKind.INT,
        "The number of unknowns with data (observations or output samples).",
    )
    NOISY = (
        "task.noisy",
        FeatureKind.BOOL,
        "Whether the data of any function is marked noisy.",
    )
    TRAINING_MODES = (
        "task.training_modes",
        FeatureKind.CATEGORIES,
        "How the unknowns can be trained: physics informed (no data), data driven "
        "(data where the unknown is defined) or hybrid (data on a part only).",
        TrainingMode,
    )


class EquationFeature(FeatureName):
    """The type and structure of the equations (`EquationFeatures`); only for tasks
    with equations that can be classified."""

    CONSTRAINTS = (
        "equations.constraints",
        FeatureKind.INT,
        "The number of constraints after normalization.",
    )
    PDE_TYPES = (
        "equations.pde_types",
        FeatureKind.CATEGORIES,
        "The types of the coupled blocks of bulk equations.",
        PdeType,
    )
    BLOCKS = (
        "equations.blocks",
        FeatureKind.INT,
        "The number of strongly coupled blocks that hold a bulk equation.",
    )
    COUPLED = (
        "equations.coupled",
        FeatureKind.BOOL,
        "Whether a block couples several unknowns (a system, not single equations).",
    )
    LINEAR = (
        "equations.linear",
        FeatureKind.BOOL,
        "Whether every unknown enters linearly.",
    )
    SPACE_ORDER = (
        "equations.space_order",
        FeatureKind.INT,
        "The highest space derivative of an unknown in a bulk equation.",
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
        "Whether a bulk equation integrates or shifts an unknown (integral "
        "operators, delays).",
    )
    INEQUALITIES = (
        "equations.inequalities",
        FeatureKind.BOOL,
        "Whether there are inequalities or complementarities.",
    )
    COMPLEMENTARITY = (
        "equations.complementarity",
        FeatureKind.BOOL,
        "Whether there are complementarities (obstacles, contact).",
    )
    CONDITIONS = (
        "equations.conditions",
        FeatureKind.INT,
        "The number of constraints that are not bulk equations (boundary, "
        "initial, interface and global conditions).",
    )
    CONDITION_KINDS = (
        "equations.condition_kinds",
        FeatureKind.CATEGORIES,
        "The kinds of the conditions.",
        ConditionKind,
    )
    CONDITIONS_MISSING = (
        "equations.conditions_missing",
        FeatureKind.INT,
        "Conditions needed but not given, summed over the unknowns; 0 if complete.",
    )
    FUNCTION_SPACES = (
        "equations.function_spaces",
        FeatureKind.CATEGORIES,
        "The first-guess function spaces of the unknowns (`FunctionSpace`): L2, H1, "
        "H2, ..., H(div), H(curl); empty without unknowns.",
    )
    MAX_SPACE = (
        "equations.max_space",
        FeatureKind.CATEGORY,
        'The strongest of these spaces, e.g. "H2"; absent without unknowns.',
    )
    MAX_SPACE_ORDER = (
        "equations.max_space_order",
        FeatureKind.INT,
        "The number of derivatives a function of the strongest space has: 0 for L2, "
        "1 for H1, H(div) and H(curl), k for Hk; absent without unknowns.",
    )
    BATCH_MODES = (
        "equations.batch_modes",
        FeatureKind.CATEGORIES,
        "How the varying functions enter the equations; absent if nothing varies.",
        BatchMode,
    )


class GeometryFeature(FeatureName):
    """The sets the functions live on (`GeometryFeatures`); every task has these,
    except `points.max`."""

    DIM = (
        "geometry.dim",
        FeatureKind.INT,
        "The spatial dimension: the summed dims of the coordinates other than time.",
    )
    DOMAINS = (
        "geometry.domains",
        FeatureKind.INT,
        "The number of spatial domains (time intervals are not counted).",
    )
    BOUNDARY_PARTS = (
        "geometry.boundary_parts",
        FeatureKind.INT,
        "The number of named parts of boundaries.",
    )
    SUBDOMAINS = (
        "geometry.subdomains",
        FeatureKind.INT,
        "The number of named parts of domains.",
    )
    INTERFACES = "geometry.interfaces", FeatureKind.INT, "The number of interfaces."
    PERIODIC = (
        "geometry.periodic",
        FeatureKind.BOOL,
        "Whether the problem declares periodic sets.",
    )
    DOMAIN_KINDS = (
        "geometry.domain_kinds",
        FeatureKind.CATEGORIES,
        "How the spatial domains are given: symbolic (no geometry), a continuous "
        "geometry, or a grid, mesh or point cloud.",
        DomainKind,
    )
    POINTS_MAX = (
        "geometry.points.max",
        FeatureKind.INT,
        "The most points of a discrete domain; absent if no domain is discrete.",
    )
    VARIES = (
        "geometry.varies",
        FeatureKind.BOOL,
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
        FeatureKind.INT,
        "The number of samples: if the inputs and outputs pair up, the instances "
        "they pair up over, one per combination of indices along the batch axes "
        "of the outputs (outputs along batch axes of 4 and 3 instances give 12; "
        "for `learn` with one batch axis, the number all functions share); "
        "otherwise the fewest of any sampled function.",
    )
    BYTES = (
        "data.bytes",
        FeatureKind.INT,
        "The size of all samples in bytes, estimated if not every shape is known; "
        "absent if a backend cannot measure its data.",
    )
    IN_MEMORY = (
        "data.in_memory",
        FeatureKind.BOOL,
        "Whether all data is in memory; false if some is read on access (memory "
        "maps, lazy datasets, files).",
    )
    SHAPES_COMPLETE = (
        "data.shapes_complete",
        FeatureKind.BOOL,
        "Whether the shape of every sample is known; false if only some samples of "
        "a lazy sequence were probed.",
    )
    INPUTS_DISCRETIZATIONS = (
        "data.inputs.discretizations",
        FeatureKind.CATEGORIES,
        "How one sample of each input is laid out.",
        Discretization,
    )
    INPUTS_FIELD = (
        "data.inputs.field",
        FeatureKind.BOOL,
        "Whether an input is a field (a grid or points), not one value per sample.",
    )
    OUTPUTS_DISCRETIZATIONS = (
        "data.outputs.discretizations",
        FeatureKind.CATEGORIES,
        "How one sample of each output is laid out.",
        Discretization,
    )
    OUTPUTS_FIELD = (
        "data.outputs.field",
        FeatureKind.BOOL,
        "Whether an output is a field (a grid or points), not one value per sample.",
    )
    POINTS_FIXED = (
        "data.points.fixed",
        FeatureKind.BOOL,
        "Whether every field has the same number of points in every sample (one "
        "discretization for all samples); absent without fields.",
    )
    POINTS_PLACED = (
        "data.points.placed",
        FeatureKind.BOOL,
        "Whether the positions of the points of every field are known: from a "
        "geometry (`on=`), or as a grid; absent without fields.",
    )
    POINTS_MIN = (
        "data.points.min",
        FeatureKind.INT,
        "The fewest points in a sample of a field; absent without fields.",
    )
    POINTS_MAX = (
        "data.points.max",
        FeatureKind.INT,
        "The most points in a sample of a field; absent without fields.",
    )
    GRIDS_SPACING = (
        "data.grids.spacing",
        FeatureKind.CATEGORY,
        "How the points of the grids of the fields are spaced: even if every grid "
        "axis of every field on a grid has equal steps (from its geometry), uneven "
        "if one has not, unknown if a grid has no geometry and its points are its "
        "array indices. Absent without fields on grids.",
        GridSpacing,
    )
