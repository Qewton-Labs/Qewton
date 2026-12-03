"""User-facing helpers that build expressions, e.g. grad(u, x) or dt(u, t).

Each helper of an operator calls it from the registry, e.g. `OPS.grad(u, x)`, so the
operator's rules apply. Python numbers and one-dimensional coordinates are accepted
as expression arguments.
Derivative axes are passed as they are and must be coordinates or products of them.
"""

from __future__ import annotations

from qewton.config.variables import Variable
from qewton.equations.geometry.sets import Interface, SetNode
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import Const, Normal, as_expr
from qewton.equations.expr.wrappers import Integral, Restrict, Shift
from qewton.equations.expr.ops import OPS


def sin(value: object) -> Expr:
    """sin(value) of a scalar expression or number."""
    return OPS.sin(value)


def cos(value: object) -> Expr:
    """cos(value) of a scalar expression or number."""
    return OPS.cos(value)


def exp(value: object) -> Expr:
    """exp(value) of a scalar expression or number."""
    return OPS.exp(value)


def dot(first: object, second: object) -> Expr:
    """The contraction of the last axis of `first` with the first axis of `second`:
    a scalar for two vectors, a vector for a matrix and a vector."""
    return OPS.dot(first, second)


def inner(first: object, second: object) -> Expr:
    """The full contraction of two values of equal shape to a scalar, e.g. A : B."""
    return OPS.inner(first, second)


def cross(first: object, second: object) -> Expr:
    """The cross product of two 3-vectors."""
    return OPS.cross(first, second)


def tangential(value: object, where: SetNode | Normal) -> Expr:
    """The tangential part v - (v·n) n of a vector on a boundary or interface `where`,
    in any dimension; e.g. the tangential traction tangential(σ·n, Γ)."""
    normal = where if isinstance(where, Normal) else Normal(where)
    return OPS.tangential(value, normal)


def transpose(value: object) -> Expr:
    """The transpose of a matrix."""
    return OPS.transpose(value)


def tr(value: object) -> Expr:
    """The trace of a square matrix (for the trace on an interface, see `trace`)."""
    return OPS.tr(value)


def sym(value: object) -> Expr:
    """The symmetric part (A + Aᵀ)/2 of a matrix, e.g. the strain sym(grad(u, x))."""
    value = as_expr(value)
    return 0.5 * (value + transpose(value))


def identity(n: int) -> Const:
    """The n × n identity matrix as a constant."""
    return Const.identity(n)


def d(value: object, axis: Variable) -> Expr:
    """The partial derivative along one coordinate, e.g. d(u, t)."""
    return OPS.d(value, axis)


def dt(value: object, time: Variable) -> Expr:
    """The time derivative. Same as d(value, time)."""
    return d(value, time)


def grad(value: object, axes: Variable) -> Expr:
    """The gradient along `axes`, a coordinate or a product such as x or x * t: a
    value of shape S gives shape S + (axes.dim,)."""
    return OPS.grad(value, axes)


def div(value: object, axes: Variable) -> Expr:
    """The divergence along `axes`: the last axis of `value`, of length axes.dim, is
    summed away, so a vector gives a scalar and a matrix a vector (row-wise)."""
    return OPS.div(value, axes)


def curl(value: object, axes: Variable) -> Expr:
    """The curl of a 3-vector along three coordinates."""
    return OPS.curl(value, axes)


def lap(value: object, axes: Variable) -> Expr:
    """The Laplacian along `axes`, the sum of the second derivatives; it keeps the
    shape of `value`."""
    return OPS.lap(value, axes)


def integral(value: object, over: SetNode) -> Expr:
    """The integral of `value` over the set `over`; the result no longer depends on
    the coordinates of `over`."""
    return Integral(as_expr(value), over)


def mean(value: object, over: SetNode) -> Expr:
    """The average of `value` over `over`: the integral divided by the integral of 1."""
    return integral(value, over) / integral(1, over)


def trace(value: object, interface: Interface, side: int) -> Expr:
    """The trace of `value` on an interface from one side: 0 is `first`, 1 is `second`."""
    if side not in (0, 1):
        raise ValueError(f"The side of an interface is 0 or 1, got {side!r}.")
    subdomain = (interface.first, interface.second)[side]
    return Restrict(Restrict(as_expr(value), subdomain), interface)


def jump(value: object, interface: Interface) -> Expr:
    """The jump of `value` across an interface: its trace from `second` minus `first`."""
    return trace(value, interface, 1) - trace(value, interface, 0)


def shift(value: object, axis: Variable, offset: object) -> Expr:
    """`value` evaluated at `axis + offset`, e.g. shift(u, t, -1) is u(t - 1)."""
    return Shift(as_expr(value), axis, as_expr(offset))
