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
    CoordinateAxes,
    Discretization,
    GridSpacing,
    SampleAxes,
)
from qewton.equations.model.batches import BatchMatcher, BatchMismatch, Instances
from qewton.equations.model.layout import PointLayout, SampleLayout
from qewton.equations.model.learning import learn
from qewton.equations.model.data import FunctionData
from qewton.equations.model.problem import Problem
from qewton.equations.model.ranges import Range, Scale
from qewton.equations.model.samples import Samples
from qewton.equations.model.shapes import Inference, infer_shapes
from qewton.equations.model.task import Role, Task, TaskError, TaskKind

__all__ = [
    "Complementary",
    "Constraint",
    "Eq",
    "Ge",
    "Le",
    "PendingConstraint",
    "Relation",
    "FunctionData",
    "CoordinateAxes",
    "Discretization",
    "GridSpacing",
    "SampleAxes",
    "BatchMatcher",
    "BatchMismatch",
    "Instances",
    "PointLayout",
    "SampleLayout",
    "Inference",
    "infer_shapes",
    "Problem",
    "Range",
    "Scale",
    "Samples",
    "Role",
    "Task",
    "TaskError",
    "TaskKind",
    "learn",
]
