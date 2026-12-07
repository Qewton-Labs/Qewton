"""Structure: what the equations look like and how the unknowns couple.

`structure.py` has the operator/source split, linearity and the decoupled axes,
`coupling.py` the scalar coupling graph, and `batching.py` with `batch_axes.py`
what each parameter axis does to the problem.
"""

from qewton.equations.analysis.structure.batch_axes import VaryingAxes
from qewton.equations.analysis.structure.batching import (
    BatchEntry,
    BatchMode,
    BatchPlacement,
    Batching,
    SplitPart,
)
from qewton.equations.analysis.structure.coupling import (
    CouplingBlock,
    CouplingGraph,
    EquationNode,
    UnknownNode,
)
from qewton.equations.analysis.structure.structure import Split, Term

__all__ = [
    "BatchEntry",
    "BatchMode",
    "Batching",
    "CouplingBlock",
    "CouplingGraph",
    "EquationNode",
    "UnknownNode",
    "BatchPlacement",
    "SplitPart",
    "Split",
    "Term",
    "VaryingAxes",
]
