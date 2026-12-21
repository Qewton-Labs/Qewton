"""Approach layer: ways to solve or learn a task, assessed against its fingerprint.

- `conditions.py`: `Condition`s on features, which hold or not, or are graded and
  weighted, and combine with `&`, `|` and `~`;
- `approach.py`: `Approach`, the registered family of approaches, each with what
  it requires and prefers, and its `Assessment`;
- `recommend.py`: `recommend`, which assesses every approach and ranks them;
- `builtin.py`: the built-in approaches, registered in this order.
"""

from qewton.problems.fingerprint.approaches.approach import (
    Approach,
    Assessment,
    Contribution,
    Family,
    Fit,
)
from qewton.problems.fingerprint.approaches.conditions import (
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
from qewton.problems.fingerprint.approaches.recommend import Recommendation, recommend
from qewton.problems.fingerprint.approaches.builtin import (
    DataDrivenDeepOnet,
    FiniteElements,
    FNOApproach,
    PCANetApproach,
    PhysicsInformedDeepOnet,
    PinnWithFcn,
)

__all__ = [
    "AllOf",
    "AnyOf",
    "Approach",
    "Assessment",
    "AtLeast",
    "AtMost",
    "Check",
    "Combination",
    "Condition",
    "Contribution",
    "DataDrivenDeepOnet",
    "Excludes",
    "Family",
    "FeatureCondition",
    "FiniteElements",
    "Fit",
    "FNOApproach",
    "Graded",
    "Has",
    "Higher",
    "Includes",
    "Is",
    "Lower",
    "Not",
    "OneOf",
    "Outcome",
    "PCANetApproach",
    "PhysicsInformedDeepOnet",
    "PinnWithFcn",
    "Recommendation",
    "recommend",
    "When",
]
