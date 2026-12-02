"""Function spaces and functions of the TensorMesh backend."""

from __future__ import annotations

import operator
from typing import Any

from qewton.backends.fem.function_space import (
    FunctionSpaceBackend,
    FunctionSpaceType,
)
from qewton.backends.fem.tensormesh._common import (
    CONTINUOUS_LAGRANGE,
    SIMPLEX_ELEMENT_TYPES,
    Function,
    Space,
    Symbol,
    check_same_mesh,
    element_type,
    mesh_order,
    nodal_tensor,
    owned_nodal_tensor,
    to_tensor,
)
from qewton.backends.fem.tensormesh._dependencies import tensormesh, torch

_MAX_ORDER = 10
# Bounds the size of the (queries x cells x vertices) temporaries when evaluating.
_EVALUATION_CHUNK_ELEMENTS = 2**24


class TensorMeshFunctionSpaceBackend(FunctionSpaceBackend):
    """A Backend that implements all operations related to TensorMesh function spaces.

    Functions are stored as one value per interpolation node of the mesh, so the
    order of a space is the order of the mesh elements. A function owns its values:
    setting them and solving write into the same tensor.
    """

    function_space_names = {FunctionSpaceType.CG: CONTINUOUS_LAGRANGE}

    # region FunctionSpaces
    @classmethod
    def create_function_space(
        cls, mesh: Any, function_type: FunctionSpaceType, order: int
    ) -> Space:
        family = cls.backend_function_space_name(function_type)
        if family != CONTINUOUS_LAGRANGE:
            raise NotImplementedError(
                "TensorMesh supports scalar continuous Lagrange (CG) spaces only."
            )
        if isinstance(order, bool):
            raise TypeError(f"The order must be an integer, got {order!r}.")
        try:
            order = operator.index(order)
        except TypeError as error:
            raise TypeError(f"The order must be an integer, got {order!r}.") from error
        if not 1 <= order <= _MAX_ORDER:
            raise NotImplementedError(
                f"TensorMesh supports Lagrange orders 1 through {_MAX_ORDER}."
            )

        found = mesh_order(mesh)
        if found != order:
            raise NotImplementedError(
                f"An order-{order} space needs a mesh with order-{order} elements, "
                f"but the mesh has '{element_type(mesh)}' (order {found}). "
                "Load a matching higher-order mesh."
            )
        return Space(mesh, family, order)

    @staticmethod
    def create_test_function(function_space: Space) -> Symbol:
        return Symbol("test", function_space)

    @staticmethod
    def create_trial_function(function_space: Space) -> Symbol:
        return Symbol("trial", function_space)

    @staticmethod
    def create_function(function_space: Space) -> Function:
        return Function(
            function_space, torch.zeros_like(function_space.mesh.points[:, 0])
        )

    @staticmethod
    def create_constant(value: Any, mesh: Any) -> Function:
        """A function of the mesh's Lagrange space with the given nodal values; it
        keeps its own copy of them."""
        space = Space(mesh, CONTINUOUS_LAGRANGE, mesh_order(mesh))
        return Function(space, owned_nodal_tensor(value, mesh))

    @staticmethod
    def set_constant_value(constant: Function, value: Any) -> None:
        constant.values.copy_(nodal_tensor(value, constant.function_space.mesh))

    # endregion

    # region Function manipulation
    @staticmethod
    def set_function_dofs(function: Function, values: Any) -> None:
        function.values.copy_(nodal_tensor(values, function.function_space.mesh))

    @staticmethod
    def get_function_value(function: Function, x: Any) -> Any:
        """Evaluates a P1 simplex function at the points `x` of shape
        ``(n_points, dim)``; returns shape ``(n_points, 1)``."""
        mesh = function.function_space.mesh
        cell_type = element_type(mesh)
        if (
            function.function_space.order != 1
            or cell_type not in SIMPLEX_ELEMENT_TYPES.values()
        ):
            raise NotImplementedError(
                "Point evaluation is currently implemented for P1 simplex spaces only."
            )
        query = _query_points(x, mesh)
        cells = mesh.cells[cell_type]
        containing, weights = _locate(query, mesh.points[cells])
        nodes = cells[containing]
        return (function.values[nodes] * weights.to(function.values.dtype)).sum(
            dim=1, keepdim=True
        )

    @staticmethod
    def get_function_dofs(function: Function) -> Any:
        """The nodal values; the tensor stays the function's, so it shows later
        changes and writes to it change the function."""
        return function.values

    @staticmethod
    def get_function_on_mesh_vertices(function: Function, mesh: Any) -> Any:
        """The values at the corner vertices, in increasing node order."""
        check_same_mesh(mesh, function.function_space.mesh)
        cell_type = element_type(mesh)
        element = tensormesh.element.element_type2element(cell_type)
        corner_columns = element.vertex.reshape(-1).tolist()
        vertex_indices = mesh.cells[cell_type][:, corner_columns].reshape(-1)
        return function.values[vertex_indices.unique(sorted=True)]

    # endregion


# region Point evaluation
def _query_points(x: Any, mesh: Any):
    dimension = mesh.points.shape[1]
    query = to_tensor(x, mesh.points)
    if query.ndim == 1:
        query = query.unsqueeze(0)
    if query.ndim != 2 or query.shape[1] != dimension:
        raise ValueError(f"Evaluation points must have shape (n_points, {dimension}).")
    return query


def _locate(query: Any, cell_points: Any):
    """For each query point, a simplex containing it and its barycentric weights."""
    origins = cell_points[:, 0]
    # The columns of each matrix are the edge vectors leaving the first vertex.
    edges = (cell_points[:, 1:] - origins[:, None]).transpose(1, 2)
    if (torch.linalg.det(edges) == 0).any():
        raise ValueError("Cannot evaluate a function on a degenerate mesh.")
    inverse_edges = torch.linalg.inv(edges)
    n_cells, n_vertices = cell_points.shape[:2]
    chunk_size = max(1, _EVALUATION_CHUNK_ELEMENTS // (n_cells * n_vertices))
    found, containing, barycentric = zip(
        *(
            _locate_chunk(points, origins, inverse_edges)
            for points in query.split(chunk_size)
        )
    )
    found_all = torch.cat(found)
    if not found_all.all():
        outside = torch.nonzero(~found_all).flatten().tolist()
        raise ValueError(f"Evaluation points outside the mesh at indices {outside}.")
    return torch.cat(containing), torch.cat(barycentric)


def _locate_chunk(points: Any, origins: Any, inverse_edges: Any):
    """Whether each point is in a cell, the first such cell, and its weights there."""
    tolerance = 100 * torch.finfo(points.dtype).eps
    local = torch.einsum("cij,qcj->qci", inverse_edges, points[:, None] - origins[None])
    weights = torch.cat((1 - local.sum(-1, keepdim=True), local), dim=-1)
    inside = ((weights >= -tolerance) & (weights <= 1 + tolerance)).all(-1)
    first = inside.int().argmax(dim=1)
    rows = torch.arange(len(points), device=points.device)
    return inside.any(dim=1), first, weights[rows, first]


# endregion
