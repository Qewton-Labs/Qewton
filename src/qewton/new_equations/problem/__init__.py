"""Problem layer: constraints and the problems made of them.

- `constraints.py`: `Relation` and `Constraint`; calling a relation (`Eq`, `Le`,
  `Ge`, `Complementary`) builds a constraint;
- `problem.py`: `Problem`, the constraints together with the declarations about
  their sets;
- `normalization.py`: `NormalConstraint`, one form for constraints written
  differently.
"""

from qewton.new_equations.problem.constraints import (
    Complementarity,
    Complementary,
    Constraint,
    Eq,
    Equality,
    Ge,
    Inequality,
    Le,
    Relation,
)
from qewton.new_equations.problem.normalization import NormalConstraint
from qewton.new_equations.problem.problem import Problem

__all__ = [
    "Complementarity",
    "Complementary",
    "Constraint",
    "Eq",
    "Equality",
    "Ge",
    "Inequality",
    "Le",
    "NormalConstraint",
    "Problem",
    "Relation",
]
