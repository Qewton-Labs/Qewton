"""roles: what a task does with each function and set, what it asks for, and the
error raised when its roles or data do not fit its problem."""

from __future__ import annotations

from enum import Enum


class TaskError(ValueError):
    """The roles or data of a task do not fit its problem."""


class Role(Enum):
    """The role of a function or set in a task.

    UNKNOWN: solved for; its data, if any, are observations. FIXED: one known value.
    VARYING: known per instance of a batch, which adds a parameter (batch) axis.
    """

    UNKNOWN = "unknown"
    FIXED = "fixed"
    VARYING = "varying"


class TaskKind(Enum):
    """What a task asks for, see `Task.kind`: learning a mapping from samples of
    inputs and outputs, an inverse problem, a parameter sweep or a forward solve."""

    LEARNED_MAPPING = "learned mapping"
    INVERSE = "inverse problem"
    PARAMETER_SWEEP = "parameter sweep"
    FORWARD = "forward solve"
