"""Classification: what kind of problem a task is.

`rows.py` gives each constraint its region and orders; `pairing.py` pairs each
equation with the unknown it determines (`assignment.py` solves the assignment);
`traces.py` reads which traces of an unknown a condition fixes; `equations.py` and
`spaces.py` classify equations and unknowns; `kinds.py` gives each condition its kind
(`complementarities.py` finds complementarities among them), `needs.py` says what each
unknown needs and `counts.py` whether it has it; `classify.py` collects their findings
(typed records, see `findings.py`) into a `Classification`.
"""

from qewton.equations.analysis.classification.classify import Classification
from qewton.equations.analysis.classification.counts import (
    ConditionCount,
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
from qewton.equations.analysis.classification.findings import Finding
from qewton.equations.analysis.classification.kinds import (
    ConditionData,
    ConditionKind,
    TraceCharacter,
    essential_traces,
)
from qewton.equations.analysis.classification.rows import Region, Row
from qewton.equations.analysis.classification.spaces import (
    FunctionSpace,
    HCurl,
    HDiv,
    Sobolev,
    SpaceGuess,
    SpaceGuesses,
)
from qewton.equations.analysis.classification.traces import (
    TraceKind,
    occurrences,
    vanishes,
)

__all__ = [
    "Classification",
    "BlockType",
    "ConditionCount",
    "ConditionData",
    "ConditionKind",
    "Count",
    "CountScope",
    "EquationType",
    "Finding",
    "FunctionSpace",
    "HCurl",
    "HDiv",
    "Inequality",
    "PdeType",
    "Region",
    "Row",
    "Sobolev",
    "SpaceGuess",
    "SpaceGuesses",
    "TraceCharacter",
    "TraceKind",
    "UnknownCount",
    "essential_traces",
    "occurrences",
    "vanishes",
]
