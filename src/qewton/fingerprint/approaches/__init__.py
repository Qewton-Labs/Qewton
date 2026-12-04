"""Approaches: ways to solve or learn a task, assessed against its fingerprint.

`Approach` subclasses state what they need and when they work well as `Condition`s
on features; `recommend(task)` assesses every registered approach and ranks them.
The built-in approaches are in `builtin.py`.
"""

from qewton.fingerprint.approaches.approach import Approach, Assessment, Family, Fit
from qewton.fingerprint.approaches.conditions import (
    AllOf,
    AnyOf,
    AtLeast,
    AtMost,
    Check,
    Condition,
    Excludes,
    FeatureCondition,
    Has,
    Includes,
    Is,
    Not,
    OneOf,
)
from qewton.fingerprint.approaches.recommend import Recommendation, recommend

# The built-in approaches, registered in this order.
from qewton.fingerprint.approaches.builtin import (
    DataDrivenDeepOnet,
    FiniteElements,
    PhysicsInformedDeepOnet,
    PinnWithFcn,
)

__all__ = [
    "Approach",
    "Assessment",
    "Family",
    "Fit",
    "AllOf",
    "AnyOf",
    "AtLeast",
    "AtMost",
    "Check",
    "Condition",
    "Excludes",
    "FeatureCondition",
    "Has",
    "Includes",
    "Is",
    "Not",
    "OneOf",
    "Recommendation",
    "recommend",
    "DataDrivenDeepOnet",
    "FiniteElements",
    "PhysicsInformedDeepOnet",
    "PinnWithFcn",
]
