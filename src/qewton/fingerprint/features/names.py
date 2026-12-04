"""The names of the features: one enum per group.

A feature name is a dotted path, "<group>.<name>", and the members of a group's enum
carry it as their value. Code refers to features by member (`TaskFeature.KIND`); a
stored fingerprint keeps the path.

A new group of features is a new subclass of `FeatureName` whose values share the
group prefix; an extractor lists the members it produces.
"""

from __future__ import annotations

from enum import Enum


class FeatureName(str, Enum):
    """Base of the enums of feature names; the value is the dotted name."""

    @property
    def group(self) -> str:
        """The first part of the name, e.g. "task"."""
        return self.value.split(".", 1)[0]

    def __str__(self) -> str:
        return self.value


class TaskFeature(FeatureName):
    """What is asked of the problem (`TaskFeatures`)."""

    KIND = "task.kind"
    EQUATIONS = "task.equations"
    TIME_DEPENDENT = "task.time_dependent"
    UNKNOWNS = "task.unknowns"
    VARYING = "task.varying"
    VARYING_SETS = "task.varying_sets"
    OBSERVED = "task.observed"
    NOISY = "task.noisy"
    TRAINING_MODES = "task.training_modes"


class EquationFeature(FeatureName):
    """The type and structure of the equations (`EquationFeatures`)."""

    CONSTRAINTS = "equations.constraints"
    PDE_TYPES = "equations.pde_types"
    BLOCKS = "equations.blocks"
    COUPLED = "equations.coupled"
    LINEAR = "equations.linear"
    SPACE_ORDER = "equations.space_order"
    TIME_ORDER = "equations.time_order"
    NONLOCAL = "equations.nonlocal"
    INEQUALITIES = "equations.inequalities"
    COMPLEMENTARITY = "equations.complementarity"
    CONDITIONS = "equations.conditions"
    CONDITION_KINDS = "equations.condition_kinds"
    CONDITIONS_MISSING = "equations.conditions_missing"
    FUNCTION_SPACES = "equations.function_spaces"
    MAX_SPACE = "equations.max_space"
    BATCH_MODES = "equations.batch_modes"


class GeometryFeature(FeatureName):
    """The sets the functions live on (`GeometryFeatures`)."""

    DIM = "geometry.dim"
    DOMAINS = "geometry.domains"
    BOUNDARY_PARTS = "geometry.boundary_parts"
    SUBDOMAINS = "geometry.subdomains"
    INTERFACES = "geometry.interfaces"
    PERIODIC = "geometry.periodic"
    DISCRETIZATIONS = "geometry.discretizations"
    POINTS_MAX = "geometry.points.max"
    VARIES = "geometry.varies"


class DataFeature(FeatureName):
    """How much data there is and how it is laid out (`DataLayoutFeatures`)."""

    SAMPLES = "data.samples"
    BYTES = "data.bytes"
    IN_MEMORY = "data.in_memory"
    SHAPES_COMPLETE = "data.shapes_complete"
    INPUTS_DISCRETIZATIONS = "data.inputs.discretizations"
    INPUTS_FIELD = "data.inputs.field"
    OUTPUTS_DISCRETIZATIONS = "data.outputs.discretizations"
    OUTPUTS_FIELD = "data.outputs.field"
    POINTS_FIXED = "data.points.fixed"
    POINTS_PLACED = "data.points.placed"
    POINTS_MIN = "data.points.min"
    POINTS_MAX = "data.points.max"
