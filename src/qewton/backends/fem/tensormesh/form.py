"""Weak forms for the TensorMesh backend.

Forms are built as small expression trees, like symbolic UFL forms. On assembly
they are lowered to TensorMesh's built-in assemblers: sums and scalar or nodal
multiples of the stiffness form ``inner(grad(u), grad(v))``, the mass form
``u * v`` and the load form ``f * v`` over volume measures.
"""

from __future__ import annotations

import math
import operator
import weakref
from dataclasses import dataclass
from functools import reduce
from typing import Any

import numpy as np

from qewton.backends.fem.form import FormBackend
from qewton.backends.fem.tensormesh._common import (
    DirichletCondition,
    Expression,
    Form,
    Function,
    Measure,
    Space,
    Symbol,
    check_same_mesh,
    nodal_tensor,
    owned_nodal_tensor,
)
from qewton.backends.fem.tensormesh._dependencies import tensormesh, torch

_STIFFNESS, _MASS, _LOAD = "stiffness", "mass", "load"


def _expression(operation: str, *operands: Any) -> Expression:
    return Expression(operation, operands)


# region Coefficients
def _function_of(name: str):
    def apply(value):
        if isinstance(value, float):
            return getattr(math, name)(value)
        return getattr(torch, name)(value)

    return apply


_OPERATIONS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
    "power": operator.pow,
    "negate": operator.neg,
    "abs": abs,
    "sqrt": _function_of("sqrt"),
    "sin": _function_of("sin"),
    "cos": _function_of("cos"),
    "exp": _function_of("exp"),
}


def _is_coefficient(value: Any) -> bool:
    """Whether the value is known at assembly time, i.e. has no test/trial function."""
    if isinstance(value, Expression):
        return value.operation in _OPERATIONS and all(
            _is_coefficient(operand) for operand in value.operands
        )
    return isinstance(value, (int, float, np.number, np.ndarray, torch.Tensor, Function))


def _evaluate(value: Any, mesh: Any):
    """Evaluate a coefficient to a float or to one value per node."""
    if isinstance(value, Expression):
        operands = [_evaluate(operand, mesh) for operand in value.operands]
        return _OPERATIONS[value.operation](*operands)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return nodal_tensor(value, mesh)


# endregion


# region Lowering
@dataclass(frozen=True)
class _Term:
    """``weight`` times a basic form; the weight is None (one), a float or nodal."""

    kind: str
    weight: Any = None

    def scaled(self, factor: Any) -> _Term:
        return _Term(self.kind, _scale(self.weight, factor))


def _scale(weight: Any, factor: Any) -> Any:
    if weight is None:
        return factor
    if factor is None:
        return weight
    return weight * factor


def _role(value: Any, mesh: Any) -> str | None:
    if isinstance(value, Symbol):
        check_same_mesh(mesh, value.function_space.mesh)
        return value.role
    return None


def _scaled_gradient(value: Any, mesh: Any) -> tuple[str, Any] | None:
    """(role, weight) if `value` is a coefficient times grad(test or trial)."""
    if not isinstance(value, Expression):
        return None
    if value.operation == "gradient":
        role = _role(value.operands[0], mesh)
        return None if role is None else (role, None)
    if value.operation == "negate":
        inner = _scaled_gradient(value.operands[0], mesh)
        return None if inner is None else (inner[0], _scale(inner[1], -1.0))
    if value.operation == "multiply":
        left, right = value.operands
        for coefficient, other in ((left, right), (right, left)):
            inner = (
                _scaled_gradient(other, mesh) if _is_coefficient(coefficient) else None
            )
            if inner is not None:
                return inner[0], _scale(inner[1], _evaluate(coefficient, mesh))
    return None


def _terms(expression: Any, mesh: Any) -> list[_Term]:
    """Lower an integrand to a list of weighted stiffness, mass and load terms."""
    if isinstance(expression, Symbol):
        raise NotImplementedError("A bare test or trial function cannot be integrated.")
    if not isinstance(expression, Expression):
        raise NotImplementedError("A form must contain the test function.")
    lower = _LOWERING.get(expression.operation)
    found = lower(expression.operands, mesh) if lower is not None else None
    if found is None:
        raise NotImplementedError(
            f"TensorMesh cannot assemble the operation '{expression.operation}' here. "
            "Supported are sums of coefficient * inner(grad(u), grad(v)), "
            "coefficient * u * v and coefficient * v integrated over a volume measure."
        )
    return found


def _sum(operands: tuple, mesh: Any) -> list[_Term]:
    return _terms(operands[0], mesh) + _terms(operands[1], mesh)


def _difference(operands: tuple, mesh: Any) -> list[_Term]:
    second = [term.scaled(-1.0) for term in _terms(operands[1], mesh)]
    return _terms(operands[0], mesh) + second


def _negation(operands: tuple, mesh: Any) -> list[_Term]:
    return [term.scaled(-1.0) for term in _terms(operands[0], mesh)]


def _quotient(operands: tuple, mesh: Any) -> list[_Term] | None:
    if not _is_coefficient(operands[1]):
        return None
    divisor = 1.0 / _evaluate(operands[1], mesh)
    return [term.scaled(divisor) for term in _terms(operands[0], mesh)]


def _pairing(operands: tuple, mesh: Any) -> list[_Term] | None:
    """inner/dot of two gradients (stiffness) or of trial and test (mass)."""
    left, right = operands
    left_gradient = _scaled_gradient(left, mesh)
    right_gradient = _scaled_gradient(right, mesh)
    if left_gradient and right_gradient:
        if {left_gradient[0], right_gradient[0]} == {"trial", "test"}:
            return [_Term(_STIFFNESS, _scale(left_gradient[1], right_gradient[1]))]
        return None
    if {_role(left, mesh), _role(right, mesh)} == {"trial", "test"}:
        return [_Term(_MASS)]
    return None


def _product(operands: tuple, mesh: Any) -> list[_Term] | None:
    """A coefficient times a form, coefficient * v (load), or u * v (mass)."""
    left, right = operands
    if _is_coefficient(left) != _is_coefficient(right):
        coefficient, other = (left, right) if _is_coefficient(left) else (right, left)
        factor = _evaluate(coefficient, mesh)
        if _role(other, mesh) == "test":
            return [_Term(_LOAD, factor)]
        return [term.scaled(factor) for term in _terms(other, mesh)]
    if {_role(left, mesh), _role(right, mesh)} == {"trial", "test"}:
        return [_Term(_MASS)]
    return None


_LOWERING = {
    "add": _sum,
    "subtract": _difference,
    "negate": _negation,
    "divide": _quotient,
    "inner": _pairing,
    "dot": _pairing,
    "multiply": _product,
}


def _lower(form: Any) -> tuple[int, list[_Term]]:
    """The rank (2: bilinear, 1: linear) and the weighted basic terms of a form."""
    if not isinstance(form, Form):
        raise TypeError("TensorMesh assembly expects a form made with `integrate`.")
    if form.measure.kind != "volume":
        raise NotImplementedError(
            f"Only volume integrals are supported, got a {form.measure.kind} measure."
        )
    terms = _terms(form.integrand, form.measure.mesh)
    is_load = [term.kind == _LOAD for term in terms]
    if all(is_load):
        return 1, terms
    if not any(is_load):
        return 2, terms
    raise ValueError("A form cannot mix terms with and without a trial function.")


# endregion


# region Assembly
# Assemblers precompute how element matrices scatter into the global matrix, which
# is expensive, so they are shared by all forms on the same mesh.
_ASSEMBLERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _assembler(mesh: Any, assembler_class: Any):
    cache = _ASSEMBLERS.setdefault(mesh, {})
    if assembler_class not in cache:
        cache[assembler_class] = assembler_class.from_mesh(mesh)
    return cache[assembler_class]


def _matrix(term: _Term, mesh: Any):
    weight = term.weight
    is_stiffness = term.kind == _STIFFNESS
    if isinstance(weight, torch.Tensor):
        if is_stiffness:
            identity = torch.eye(
                mesh.points.shape[1], dtype=mesh.points.dtype, device=mesh.points.device
            )
            assembler = _assembler(mesh, tensormesh.AnisotropicLaplaceElementAssembler)
            return assembler(
                mesh.points, point_data={"A": weight[:, None, None] * identity}
            )
        assembler = _assembler(mesh, tensormesh.ScaledMassElementAssembler)
        return assembler(mesh.points, point_data={"c": weight})

    assembler_class = (
        tensormesh.LaplaceElementAssembler
        if is_stiffness
        else tensormesh.MassElementAssembler
    )
    matrix = _assembler(mesh, assembler_class)(mesh.points)
    return matrix if weight is None else matrix * weight


# endregion


def mass_matrix(mesh: Any):
    """The mass matrix of the mesh's Lagrange space."""
    return _matrix(_Term(_MASS), mesh)


def assemble_load(terms: list[_Term], mesh: Any, mass: Any = None):
    """The load vector of rank-1 `terms`: the mass matrix times the nodal source.
    `mass` is a mass matrix of the mesh to reuse, if one is at hand."""
    if mass is None:
        mass = mass_matrix(mesh)
    weights = [nodal_tensor(term.weight, mesh) for term in terms]
    return mass @ reduce(operator.add, weights)


# endregion


# region Boundary selection
def _node_mask(boundary: Any, mesh: Any):
    """The nodes a Dirichlet condition constrains; see `build_dirichlet`."""
    device = mesh.points.device
    if callable(boundary):
        selected = torch.as_tensor(boundary(mesh.points.T), device=device)
        if selected.dtype != torch.bool or tuple(selected.shape) != (mesh.n_points,):
            raise ValueError(
                "A boundary marker must return one boolean per node for points of "
                "shape (dim, n_points)."
            )
        return selected & mesh.boundary_mask
    if isinstance(boundary, str):
        if boundary in mesh.side_sets:
            return mesh.side_set_mask(boundary)
        if boundary in mesh.point_sets:
            return mesh.point_set_mask(boundary)
        raise ValueError(f"The mesh has no side set or point set named {boundary!r}.")
    selected = torch.as_tensor(boundary, device=device)
    if selected.dtype != torch.bool:
        raise ValueError(
            "Select the constrained nodes with a boolean mask, a marker callable or "
            "the name of a side or point set; TensorMesh has no facet indices "
            "(which an integer array means for FEniCSx)."
        )
    if tuple(selected.shape) != (mesh.n_points,):
        raise ValueError("A boolean node selection needs one entry per mesh node.")
    return selected


# endregion


class TensorMeshFormBackend(FormBackend):  # pylint: disable=too-many-public-methods
    """A FormBackend for TensorMesh; the protocol has one method per operation.

    Expressions are plain symbolic trees; they are lowered to TensorMesh's
    assemblers when assembled. Operations that cannot be lowered raise
    ``NotImplementedError`` on assembly.
    """

    # region Math operations
    @staticmethod
    def add(a: Any, b: Any) -> Any:
        return _expression("add", a, b)

    @staticmethod
    def multiply(a: Any, b: Any) -> Any:
        return _expression("multiply", a, b)

    @staticmethod
    def subtract(a: Any, b: Any) -> Any:
        return _expression("subtract", a, b)

    @staticmethod
    def divide(a: Any, b: Any) -> Any:
        return _expression("divide", a, b)

    @staticmethod
    def power(a: Any, b: Any) -> Any:
        return _expression("power", a, b)

    @staticmethod
    def negate(a: Any) -> Any:
        return _expression("negate", a)

    @staticmethod
    def abs(a: Any) -> Any:
        return _expression("abs", a)

    @staticmethod
    def sqrt(a: Any) -> Any:
        return _expression("sqrt", a)

    @staticmethod
    def sin(a: Any) -> Any:
        return _expression("sin", a)

    @staticmethod
    def cos(a: Any) -> Any:
        return _expression("cos", a)

    @staticmethod
    def exp(a: Any) -> Any:
        return _expression("exp", a)

    @staticmethod
    def dot(a: Any, b: Any) -> Any:
        return _expression("dot", a, b)

    @staticmethod
    def transpose(a: Any) -> Any:
        return _expression("transpose", a)

    @staticmethod
    def inner(a: Any, b: Any) -> Any:
        return _expression("inner", a, b)

    # endregion

    # region Assembly
    @staticmethod
    def assemble(form: Any) -> Any:
        """Assembles a form depending on its rank.

        Returns:
            rank 1 (linear form): a tensor with one entry per node.
            rank 2 (bilinear form): a ``tensormesh.sparse.SparseMatrix``.
        """
        rank, terms = _lower(form)
        mesh = form.measure.mesh
        if rank == 1:
            return assemble_load(terms, mesh)
        return reduce(operator.add, (_matrix(term, mesh) for term in terms))

    # endregion

    # region Derivatives
    @staticmethod
    def gradient(u: Any) -> Any:
        return _expression("gradient", u)

    @staticmethod
    def rotation(u: Any) -> Any:
        return _expression("rotation", u)

    @staticmethod
    def divergence(u: Any) -> Any:
        return _expression("divergence", u)

    @staticmethod
    def derivative(u: Any, direction: int = 0) -> Any:
        return _expression("derivative", u, direction)

    @staticmethod
    def time_derivative(u: Any, order: int) -> Any:
        raise NotImplementedError("TensorMesh does not support Qewton time derivatives.")

    @staticmethod
    def hessian(u: Any) -> Any:
        return _expression("hessian", u)

    @staticmethod
    def symmetric_gradient(u: Any) -> Any:
        return _expression("symmetric_gradient", u)

    @staticmethod
    def jacobian(u: Any) -> Any:
        return _expression("jacobian", u)

    # endregion

    # region Integrals
    @staticmethod
    def integrate(form: Any, measure: Any) -> Any:
        """Integrates the integrand `form` over `measure` from the mesh backend."""
        if not isinstance(measure, Measure):
            raise TypeError(
                "TensorMesh forms require a measure from TensorMeshMeshBackend."
            )
        return Form(form, measure)

    # endregion

    # region Boundary conditions
    @staticmethod
    def build_dirichlet(
        boundary_value: Any, boundary: Any, function_space: Space
    ) -> DirichletCondition:
        """Builds a Dirichlet boundary condition.

        Args:
            boundary_value: A function of the space, whose values at the time of a
                solve are used; or a number, an array or tensor with one value per
                node, or a callable ``x -> values`` evaluated at the node
                coordinates now, of which the condition keeps a copy.
            boundary: The nodes to constrain:

                - a callable marker ``x -> bool tensor``: the boundary nodes it
                  selects, as the boundary facets FEniCSx's markers select;
                - the name of a side set or point set of the mesh;
                - a boolean mask with one entry per node: exactly those nodes,
                  interior ones included (e.g. to pin a value).

                Integer arrays are refused: for FEniCSx they are facet indices,
                which TensorMesh does not have.
            function_space: The function space the condition acts on.

        ``x`` has the shape ``(dim, n_points)`` and lives on the mesh's device.
        """
        mesh = function_space.mesh
        mask = _node_mask(boundary, mesh)
        if isinstance(boundary_value, Function):
            check_same_mesh(mesh, boundary_value.function_space.mesh)
            value = boundary_value
        elif callable(boundary_value):
            value = owned_nodal_tensor(boundary_value(mesh.points.T), mesh)
        else:
            value = owned_nodal_tensor(boundary_value, mesh)
        return DirichletCondition(mask, value, function_space)

    @staticmethod
    def boundary_normal(mesh: Any) -> Any:
        return _expression("boundary_normal", mesh)

    # endregion
