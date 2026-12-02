"""The objects of the TensorMesh FEM backend and the helpers its modules share.

A `Function` owns its values: one entry per interpolation node of the mesh, on the
mesh's device. Setting values writes into that tensor, and so does a solve, so a
tensor obtained from `get_function_dofs` always shows the current values, as the
array of a FEniCSx function does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from qewton.backends.fem.solve import LinearSolverOptions
from qewton.backends.fem.tensormesh._dependencies import tensormesh, torch

CONTINUOUS_LAGRANGE = "continuous_lagrange"
SIMPLEX_ELEMENT_TYPES = {1: "line", 2: "triangle", 3: "tetra"}


# region Backend objects
@dataclass(frozen=True)
class Space:
    """A function space: the family name, the order and the mesh it lives on."""

    mesh: Any
    function_type: str
    order: int


@dataclass
class Function:
    """A function of a space, stored as one value per interpolation node."""

    function_space: Space
    values: Any


@dataclass(frozen=True)
class Symbol:
    """A test or trial function in a weak form."""

    role: str
    function_space: Space


@dataclass(frozen=True)
class Expression:
    """One operation of a weak form, e.g. ``gradient(u)`` or ``a * b``."""

    operation: str
    operands: tuple[Any, ...]


@dataclass(frozen=True)
class Measure:
    """An integration domain of a mesh: "volume", "boundary" or "interface"."""

    mesh: Any
    kind: str


@dataclass(frozen=True)
class Form:
    """An integrand integrated over a measure."""

    integrand: Any
    measure: Measure


@dataclass(frozen=True)
class DirichletCondition:
    """Prescribed values on the nodes of `mask`.

    `value` is a nodal tensor, or a `Function` whose values at the time of a solve
    are used.
    """

    mask: Any
    value: Any
    function_space: Space


@dataclass
class LinearHandle:
    """The state of a linear solver, reused across solves.

    `operator` is the assembled bilinear form and `load_matrix` the mass matrix
    the load vector is assembled with. `condenser` eliminates the Dirichlet nodes;
    `condensed` is the operator on the free nodes and `factorization` its LU
    factors, when the plan factorizes. Everything but the condenser is rebuilt when
    the operator is reassembled.
    """

    bilinear_form: Form
    linear_form: Form
    boundary_conditions: tuple[DirichletCondition, ...]
    solution: Function
    options: LinearSolverOptions
    plan: Any
    condenser: Any
    operator: Any = None
    load_matrix: Any = None
    condensed: Any = None
    factorization: Any = None
    extras: dict[str, Any] = field(default_factory=dict)


# endregion


# region Helpers
def element_type(mesh: Any) -> str:
    """The single element type of the highest dimension in the mesh."""
    found = mesh.default_element_type
    if not isinstance(found, str):
        raise NotImplementedError(
            "The backend requires exactly one top-dimensional element type per mesh, "
            f"got {found}."
        )
    if found not in tensormesh.element.element_type2order:
        raise NotImplementedError(f"The element type '{found}' is not supported.")
    return found


def mesh_order(mesh: Any) -> int:
    """The polynomial order of the mesh elements, e.g. 2 for 'triangle6'."""
    return tensormesh.element.element_type2order[element_type(mesh)]


def check_same_mesh(mesh: Any, other_mesh: Any) -> None:
    if mesh is not other_mesh:
        raise ValueError("All objects of a problem must be defined on the same mesh.")


def to_tensor(value: Any, reference: Any):
    """`value` as a tensor of the dtype and device of `reference`; it may share the
    memory of `value`."""
    return torch.as_tensor(value, dtype=reference.dtype, device=reference.device)


def nodal_tensor(value: Any, mesh: Any):
    """`value` read as one scalar per interpolation node of the mesh.

    Accepts a number, an array or tensor with one entry per node, or a `Function`
    of the mesh, whose own tensor is returned (so its later changes stay visible).
    The result may share memory with `value`; copy it to keep it.
    """
    if isinstance(value, Function):
        check_same_mesh(mesh, value.function_space.mesh)
        return value.values
    tensor = to_tensor(value, mesh.points)
    if tensor.ndim == 0:
        return tensor.expand(mesh.n_points)
    if tuple(tensor.shape) != (mesh.n_points,):
        raise ValueError(
            f"Expected a scalar or one value per mesh node ({mesh.n_points}), "
            f"got shape {tuple(tensor.shape)}."
        )
    return tensor


def owned_nodal_tensor(value: Any, mesh: Any):
    """`nodal_tensor(value, mesh)` in memory of its own."""
    return nodal_tensor(value, mesh).clone()


# endregion
