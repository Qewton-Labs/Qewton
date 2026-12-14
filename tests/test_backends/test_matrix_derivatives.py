"""Test matrix of derivatives over graphs: operator × field × mode × float dtype × backend.

Each cell traces a function into a graph (`FromFunctionNode`): from the input x
a field u is built from Qewton nodes, and a derivative node
differentiates it. The graph runs on x, and the result is compared with
the operator applied to the analytic Jacobian (and Hessian) of the field
in NumPy. Derivatives are taken through the graph, as every backend must
support them (backends REQUIREMENTS R16), in every `DifferentiationMode` of the operator and
in `AUTO`. Fields an operator does not apply to are left out by
`APPLIES`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS
from backend_cases import FLOAT_DTYPES, assert_matches

from qewton.algorithms.building_blocks.array_operations import ConcatNode, Unflatten
from qewton.algorithms.building_blocks.derivatives import Partial
from qewton.algorithms.building_blocks.math import Cos, Sin
from qewton.backends.grad import FIRST_ORDER_MODES, SECOND_ORDER_MODES, DifferentiationMode
from qewton.config import dtypes as qd
from qewton.graphs.control_nodes.graph_node import FromFunctionNode

N = 7


def _concat(*parts):
    return ConcatNode(concat_dim=-1, num_of_input_ports=len(parts))(*parts)


def _c(x, i):
    return x[..., i : i + 1]


@dataclass
class Field:
    """u(x) from Qewton nodes (`build`, on a tracking object of x with
    `dim` components) and in NumPy with its Jacobian (N, k, dim) and, for a
    scalar field, its Hessian (N, dim, dim). `shape` is u's feature shape."""

    dim: int
    shape: tuple[int, ...]
    build: Callable
    u: Callable
    jacobian: Callable
    hessian: Callable | None = None


def _poly_jacobian(x):
    x0, x1 = x[:, 0], x[:, 1]
    return np.stack([2 * x0 * x1, x0**2 + 3 * x1**2], -1)[:, None, :]


def _trig_jacobian(x):
    x0, x1 = x[:, 0], x[:, 1]
    return np.stack([np.cos(x0) * x1**2, 2 * np.sin(x0) * x1], -1)[:, None, :]


FIELDS = {
    "poly": Field(
        2, (1,),
        lambda x: _c(x, 0) ** 2 * _c(x, 1) + _c(x, 1) ** 3,
        lambda x: x[:, :1] ** 2 * x[:, 1:] + x[:, 1:] ** 3,
        _poly_jacobian,
        lambda x: np.stack([np.stack([2 * x[:, 1], 2 * x[:, 0]], -1),
                            np.stack([2 * x[:, 0], 6 * x[:, 1]], -1)], -2),
    ),
    "trig": Field(
        2, (1,),
        lambda x: Sin()(_c(x, 0)) * _c(x, 1) ** 2,
        lambda x: np.sin(x[:, :1]) * x[:, 1:] ** 2,
        _trig_jacobian,
        lambda x: np.stack([np.stack([-np.sin(x[:, 0]) * x[:, 1] ** 2, 2 * np.cos(x[:, 0]) * x[:, 1]], -1),
                            np.stack([2 * np.cos(x[:, 0]) * x[:, 1], 2 * np.sin(x[:, 0])], -1)], -2),
    ),
    "linear": Field(
        3, (1,),
        lambda x: 2.0 * _c(x, 0) - _c(x, 1) + 3.0 * _c(x, 2),
        lambda x: 2 * x[:, :1] - x[:, 1:2] + 3 * x[:, 2:],
        lambda x: np.broadcast_to(np.array([[[2.0, -1.0, 3.0]]]), (len(x), 1, 3)),
        lambda x: np.zeros((len(x), 3, 3)),
    ),
    "field_2d": Field(
        2, (2,),
        lambda x: _concat(_c(x, 0) ** 2 * _c(x, 1), Sin()(_c(x, 1))),
        lambda x: np.concatenate([x[:, :1] ** 2 * x[:, 1:], np.sin(x[:, 1:])], -1),
        lambda x: np.stack([np.stack([2 * x[:, 0] * x[:, 1], x[:, 0] ** 2], -1),
                            np.stack([0 * x[:, 0], np.cos(x[:, 1])], -1)], -2),
    ),
    "field_3d": Field(
        3, (3,),
        lambda x: _concat(_c(x, 1) * _c(x, 2), _c(x, 0) ** 2, Sin()(_c(x, 0)) * _c(x, 2)),
        lambda x: np.stack([x[:, 1] * x[:, 2], x[:, 0] ** 2, np.sin(x[:, 0]) * x[:, 2]], -1),
        lambda x: np.stack([np.stack([0 * x[:, 0], x[:, 2], x[:, 1]], -1),
                            np.stack([2 * x[:, 0], 0 * x[:, 0], 0 * x[:, 0]], -1),
                            np.stack([np.cos(x[:, 0]) * x[:, 2], 0 * x[:, 0], np.sin(x[:, 0])], -1)], -2),
    ),
    "matrix_2d": Field(
        2, (2, 2),
        lambda x: Unflatten(axis=-1, sizes=(2, 2))(
            _concat(_c(x, 0) ** 2, _c(x, 0) * _c(x, 1), Cos()(_c(x, 1)), _c(x, 0) + _c(x, 1))),
        lambda x: np.stack([x[:, 0] ** 2, x[:, 0] * x[:, 1], np.cos(x[:, 1]), x[:, 0] + x[:, 1]], -1).reshape(-1, 2, 2),
        # d M_ij / d x_k as (N, 4, 2), rows in the order of the flat matrix
        lambda x: np.stack([np.stack([2 * x[:, 0], 0 * x[:, 0]], -1),
                            np.stack([x[:, 1], x[:, 0]], -1),
                            np.stack([0 * x[:, 0], -np.sin(x[:, 1])], -1),
                            np.stack([1 + 0 * x[:, 0], 1 + 0 * x[:, 0]], -1)], -2),
    ),
}


def _rotation(j):
    return np.stack([j[:, 2, 1] - j[:, 1, 2], j[:, 0, 2] - j[:, 2, 0], j[:, 1, 0] - j[:, 0, 1]], -1)


@dataclass
class Operator:
    """`apply(u, x, n, mode)` on tracking objects (n: unit normals) in a
    `DifferentiationMode`, its reference from the field, x and n in NumPy,
    and its order (which modes it has)."""

    apply: Callable
    reference: Callable
    order: int = 1

    def modes(self) -> list[DifferentiationMode]:
        return [DifferentiationMode.AUTO, *(FIRST_ORDER_MODES if self.order == 1 else SECOND_ORDER_MODES)]


OPERATORS = {
    "gradient": Operator(lambda u, x, n, d: u.gradient(x, d), lambda f, x, n: f.jacobian(x)[:, 0]),
    "partial": Operator(lambda u, x, n, d: Partial(differentiation=d)(u, x), lambda f, x, n: f.jacobian(x)[:, 0]),
    "normal_derivative": Operator(lambda u, x, n, d: u.normal_derivative(n, x, d),
                                  lambda f, x, n: (f.jacobian(x)[:, 0] * n).sum(-1, keepdims=True)),
    "laplacian": Operator(lambda u, x, n, d: u.laplacian(x, d),
                          lambda f, x, n: np.trace(f.hessian(x), axis1=1, axis2=2)[:, None], order=2),
    "hessian": Operator(lambda u, x, n, d: u.hessian(x, d), lambda f, x, n: f.hessian(x), order=2),
    "gradient_of_gradient": Operator(lambda u, x, n, d: _c(u.gradient(x, d), 0).gradient(x, d),
                                     lambda f, x, n: f.hessian(x)[:, 0]),
    "divergence": Operator(lambda u, x, n, d: u.div(x, d),
                           lambda f, x, n: np.trace(f.jacobian(x), axis1=1, axis2=2)[:, None]),
    "jacobian": Operator(lambda u, x, n, d: u.jac(x, d), lambda f, x, n: f.jacobian(x)),
    "symmetric_gradient": Operator(lambda u, x, n, d: u.sym_grad(x, d),
                                   lambda f, x, n: 0.5 * (f.jacobian(x) + f.jacobian(x).transpose(0, 2, 1))),
    "rotation": Operator(lambda u, x, n, d: u.rot(x, d), lambda f, x, n: _rotation(f.jacobian(x))),
    "matrix_divergence": Operator(lambda u, x, n, d: u.matrix_div(x, d),
                                  lambda f, x, n: f.jacobian(x).reshape(len(x), 2, 2, 2).diagonal(axis1=2, axis2=3).sum(-1)),
}

SCALAR = ["poly", "trig", "linear"]
SQUARE = ["field_2d", "field_3d"]

#: The fields each operator applies to.
APPLIES = {
    "gradient": SCALAR, "partial": SCALAR, "normal_derivative": SCALAR, "laplacian": SCALAR,
    "hessian": SCALAR, "gradient_of_gradient": SCALAR,
    "divergence": SQUARE, "jacobian": SQUARE, "symmetric_gradient": SQUARE, "rotation": ["field_3d"],
    "matrix_divergence": ["matrix_2d"],
}


#: (backend name, operator, field, float dtype name) -> reason; strict xfail until fixed.
KNOWN_DEFECTS: dict[tuple[str, str, str, str], str] = {}


def _cells():
    for op, fields in APPLIES.items():
        for field_name in fields:
            for mode in OPERATORS[op].modes():
                for dtype in FLOAT_DTYPES:
                    yield pytest.param(op, field_name, mode, dtype,
                                       id=f"{op}-{field_name}-{mode.name.lower()}-{dtype.__name__}")


def test_every_operator_has_fields():
    assert set(APPLIES) == set(OPERATORS)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("op, field_name, mode, float_dtype", list(_cells()))
def test_derivative(backend, op, field_name, mode, float_dtype, request):
    reason = KNOWN_DEFECTS.get((backend.__name__, op, field_name, float_dtype.__name__))
    if reason is not None:
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))
    field, operator = FIELDS[field_name], OPERATORS[op]
    numpy_type = np.float32 if float_dtype is qd.Float32 else np.float64
    rng = np.random.default_rng(1)
    x = rng.uniform(-1.0, 1.0, (N, field.dim)).astype(numpy_type)
    n = rng.normal(size=(N, field.dim))
    n = (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype(numpy_type)

    def traced(x_in, n_in):
        return operator.apply(field.build(x_in), x_in, n_in, mode)

    if op != "normal_derivative":
        node = FromFunctionNode(lambda x_in: traced(x_in, None), backend=backend)
        result = node(backend.build_tensor(x, dtype=float_dtype))
    else:
        node = FromFunctionNode(traced, backend=backend)
        result = node(backend.build_tensor(x, dtype=float_dtype), backend.build_tensor(n, dtype=float_dtype))

    expected = operator.reference(field, x.astype(np.float64), n.astype(np.float64)).astype(numpy_type)
    assert_matches(np.asarray(backend.to_numpy(result)), expected, rtol_scale=10.0)
