"""The TensorMesh FEM backend: assembly and solves on torch tensors."""

from typing import Any

import numpy as np

from qewton.backends.fem.base import FEMBackend
from qewton.backends.fem.tensormesh.form import TensorMeshFormBackend
from qewton.backends.fem.tensormesh.function_space import (
    TensorMeshFunctionSpaceBackend,
)
from qewton.backends.fem.tensormesh.mesh import TensorMeshMeshBackend
from qewton.backends.fem.tensormesh.solve import TensorMeshSolveBackend
from qewton.backends.torch.base import TorchBackend
from qewton.config import dtypes as qt_dtypes


class TensorMeshBackend(FEMBackend):
    """A Backend that implements all operations related to TensorMesh.

    TensorMesh assembles and solves on torch tensors, on the device of the mesh.
    It supports scalar continuous Lagrange spaces of the order of the mesh elements
    (lines, triangles, quadrilaterals, tetrahedra, hexahedra; orders 1 to 10 where
    TensorMesh has them) and weak forms made of stiffness, mass and load terms with
    scalar or nodal coefficients over volume measures. Anything else raises
    ``NotImplementedError``.
    """

    form = TensorMeshFormBackend
    function_space = TensorMeshFunctionSpaceBackend
    comp = TorchBackend
    solve = TensorMeshSolveBackend
    mesh = TensorMeshMeshBackend

    @classmethod
    def from_numpy(cls, data: Any, dtype: Any = qt_dtypes.Float32) -> Any:
        return cls.comp.from_numpy(data, dtype)

    @classmethod
    def to_numpy(cls, tensor: Any) -> np.ndarray:
        return cls.comp.to_numpy(tensor)
