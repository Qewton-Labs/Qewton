"""Classification: what kind of problem a task is.

`rows.py` gives each constraint its region and orders; `pairing.py` pairs each
equation with the unknown it determines; `traces.py` reads which traces of an unknown
a condition fixes; `equations.py`, `conditions.py` and `spaces.py` classify equations,
conditions and unknowns, and `classify.py` collects their findings (typed records,
see `facts.py`) into a `Classification`.
"""

from qewton.equations.analysis.classification.classify import Classification
from qewton.equations.analysis.classification.conditions import (
    ConditionCount,
    ConditionData,
    ConditionKind,
    Count,
    CountScope,
    UnknownCount,
)
from qewton.equations.analysis.classification.equations import (
    BlockType,
    EquationType,
    Inequality,
    PdeType,
)
from qewton.equations.analysis.classification.facts import Fact, Finding, FindingKind
from qewton.equations.analysis.classification.spaces import FunctionSpace, SpaceGuess

__all__ = [
    "Classification",
    "BlockType",
    "ConditionCount",
    "ConditionData",
    "ConditionKind",
    "Count",
    "CountScope",
    "EquationType",
    "Fact",
    "Finding",
    "FindingKind",
    "FunctionSpace",
    "Inequality",
    "PdeType",
    "SpaceGuess",
    "UnknownCount",
]
