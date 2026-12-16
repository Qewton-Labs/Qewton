"""TensorMesh FEM backend.

Importing it checks its optional dependencies (``pip install "qewton[tensormesh]"``)
and raises an ImportError that says what is missing or in the way.
"""

from qewton.backends.fem.tensormesh._common import (
    DirichletCondition,
    Function,
    LinearHandle,
    Space,
)
from qewton.backends.fem.tensormesh.base import TensorMeshBackend
from qewton.backends.fem.tensormesh.solve import SolverPlan

__all__ = [
    "DirichletCondition",
    "Function",
    "LinearHandle",
    "SolverPlan",
    "Space",
    "TensorMeshBackend",
]
