"""Approaches: ways to solve or learn a task, assessed against its fingerprint.

`Approach` subclasses state what they need and when they work well as `Condition`s
on features, the latter graded and weighted; `recommend(task)` assesses every
registered approach and ranks them by fit and score. A suitable approach suggests
first `Setting`s for the parameters of its component.
The built-in approaches are in `builtin.py`.
"""

from qewton.fingerprint.approaches.approach import (
    Approach,
    Assessment,
    Contribution,
    Family,
    Fit,
    Setting,
)
from qewton.fingerprint.approaches.conditions import (
    AllOf,
    AnyOf,
    AtLeast,
    AtMost,
    Check,
    Combination,
    Condition,
    Excludes,
    FeatureCondition,
    Graded,
    Has,
    Higher,
    Includes,
    Is,
    Lower,
    Not,
    OneOf,
    Outcome,
    When,
)
from qewton.fingerprint.approaches.recommend import Recommendation, recommend

# The built-in approaches, registered in this order.
from qewton.fingerprint.approaches.builtin import (
    DataDrivenDeepOnet,
    FiniteElements,
    FNOApproach,
    Nonlinearity,
    PCANetApproach,
    PhysicsInformedDeepOnet,
    PinnWithFcn,
)

__all__ = [
    "Approach",
    "Assessment",
    "Contribution",
    "Family",
    "Fit",
    "Setting",
    "AllOf",
    "AnyOf",
    "AtLeast",
    "AtMost",
    "Check",
    "Combination",
    "Condition",
    "Excludes",
    "FeatureCondition",
    "Graded",
    "Has",
    "Higher",
    "Includes",
    "Is",
    "Lower",
    "Not",
    "OneOf",
    "Outcome",
    "When",
    "Recommendation",
    "recommend",
    "DataDrivenDeepOnet",
    "FiniteElements",
    "FNOApproach",
    "Nonlinearity",
    "PCANetApproach",
    "PhysicsInformedDeepOnet",
    "PinnWithFcn",
]
