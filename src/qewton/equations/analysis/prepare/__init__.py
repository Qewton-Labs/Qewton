"""Prepare: check a problem and bring it into the form the other passes expect.

`validation.py` checks what only shows across constraints, `normalization.py`
rewrites the problem (time lifting, residual form), and `signatures.py` says what
each function is. The shapes of the functions come from `model/shapes.py`.
"""

from qewton.equations.analysis.prepare.normalization import Normalized, normalize
from qewton.equations.analysis.prepare.signatures import (
    Signature,
    Signatures,
    evaluation_sets,
)
from qewton.equations.analysis.prepare.validation import validate

__all__ = [
    "Normalized",
    "normalize",
    "Signature",
    "Signatures",
    "evaluation_sets",
    "validate",
]
