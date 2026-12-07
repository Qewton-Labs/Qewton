"""The model layer: constraints, the Problem that collects them, and Tasks.

A `Problem` is mathematics only; a `Task` says what to do with it: which functions
are unknown, which are given, and which vary per instance. `learn` makes the task of
learning a mapping from data, with or without equations.
"""

from qewton.equations.model.constraints import (
    Complementary,
    Constraint,
    Eq,
    Ge,
    Le,
    PendingConstraint,
    Relation,
)
from qewton.equations.model.axes import (
    BatchRule,
    ConfigurationReader,
    CoordinateAxes,
    Discretization,
    GridSpacing,
    SampleAxes,
    UnreadableShape,
)
from qewton.equations.model.batches import (
    BatchAxisAssigner,
    BatchMatcher,
    BatchMismatch,
    Instances,
)
from qewton.equations.model.points import PointLayout
from qewton.equations.model.readings import (
    ConfiguredReading,
    InputOrderReading,
    PlacedReading,
    SampleReading,
    ShapeReading,
)
from qewton.equations.model.layout import SampleLayout
from qewton.equations.model.readers import (
    ConfiguredReader,
    InputOrderReader,
    SampleReader,
)
from qewton.equations.model.samples import (
    FileSamples,
    LazySamples,
    ListSamples,
    Samples,
    StackedSamples,
)
from qewton.equations.model.values import (
    DataValue,
    ExpressionValue,
    NoValue,
    PlainValue,
    RangeValue,
    SamplesValue,
)
from qewton.equations.model.data import FunctionData
from qewton.equations.model.roles import Role, TaskError, TaskKind
from qewton.equations.model.checks import DataChecker
from qewton.equations.model.task import LearnedMapping, Task
from qewton.equations.model.builder import TaskBuilder
from qewton.equations.model.problem import Problem
from qewton.equations.model.learning import learn
from qewton.equations.model.ranges import Range, Scale
from qewton.equations.model.shapes import Inference, constraint_shape, infer_shapes

__all__ = [
    "Complementary",
    "Constraint",
    "Eq",
    "Ge",
    "Le",
    "PendingConstraint",
    "Relation",
    "BatchRule",
    "ConfigurationReader",
    "CoordinateAxes",
    "Discretization",
    "GridSpacing",
    "SampleAxes",
    "UnreadableShape",
    "BatchAxisAssigner",
    "BatchMatcher",
    "BatchMismatch",
    "Instances",
    "PointLayout",
    "ConfiguredReading",
    "InputOrderReading",
    "PlacedReading",
    "SampleReading",
    "ShapeReading",
    "SampleLayout",
    "ConfiguredReader",
    "InputOrderReader",
    "SampleReader",
    "FileSamples",
    "LazySamples",
    "ListSamples",
    "Samples",
    "StackedSamples",
    "DataValue",
    "ExpressionValue",
    "NoValue",
    "PlainValue",
    "RangeValue",
    "SamplesValue",
    "FunctionData",
    "Role",
    "TaskError",
    "TaskKind",
    "DataChecker",
    "LearnedMapping",
    "Task",
    "TaskBuilder",
    "Problem",
    "learn",
    "Range",
    "Scale",
    "Inference",
    "constraint_shape",
    "infer_shapes",
]
