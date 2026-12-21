"""The lowerings: every expression class and operator has one, each computes its
closed form at known functions, and each refusal names why."""

# pylint: disable=missing-function-docstring
from __future__ import annotations

import inspect
import math

import pytest
import torch

from qewton.config.variables import Variable
from qewton.problems.equations import (
    OPS,
    Const,
    Coord,
    Eq,
    Expr,
    FunctionSymbol,
    Integral,
    Mean,
    Normal,
    Restrict,
    Tangent,
    cos,
    cross,
    curl,
    d,
    div,
    dot,
    exp,
    grad,
    inner,
    lap,
    sin,
    sym,
    tr,
    transpose,
)
from qewton.problems.equations import expressions
from qewton.problems.formulations import NodeLowering, OperatorLowering, Residual
from qewton.problems.formulations.tests.fields import (
    NORMAL,
    Gamma,
    I,
    Omega,
    Space,
    evaluate,
    q,
    t,
    u,
    v,
    values,
    w,
    x,
    y,
)

# The base classes of the expression classes, which no node is an instance of only.
BASES = {
    expressions.Expr: "the base of all expressions",
    expressions.Leaf: "the base of the leaves",
    expressions.Wrapper: "the base of the wrappers",
    expressions.FrameVector: "the base of Normal and Tangent",
}


def expression_classes() -> list[type]:
    return [
        kind
        for name in expressions.__all__
        if inspect.isclass(kind := getattr(expressions, name))
        and issubclass(kind, Expr)
        and kind not in BASES
    ]


class TestTables:
    @pytest.mark.parametrize("operator", list(OPS.values()), ids=list(OPS))
    def test_every_operator_has_a_lowering(self, operator):
        assert OperatorLowering.of(operator).computes

    @pytest.mark.parametrize("kind", expression_classes(), ids=lambda k: k.__name__)
    def test_every_expression_class_has_a_lowering(self, kind):
        table = {
            key
            for lowering in NodeLowering.registry.values()
            for key in lowering.computes
        }
        assert any(base in table for base in kind.__mro__)

    def test_a_second_lowering_of_a_class_is_refused(self):
        with pytest.raises(TypeError, match="subclass that lowering"):

            class _Twice(NodeLowering):  # pylint: disable=unused-variable
                computes = (FunctionSymbol,)

                def value(self, node, evaluation):
                    return None


def x1(at):
    return at["x"][:, :1]


def x2(at):
    return at["x"][:, 1:]


def column(*parts):
    return torch.cat(parts, dim=1)


# Each case: an expression, the set it is evaluated on, and its closed form.
VALUES = {
    "u": (u, Omega, lambda a: a["u"]),
    "grad u": (grad(u, x), Omega, lambda a: column(2 * x1(a) * x2(a), x1(a) ** 2)),
    "lap u": (lap(u, x), Omega, lambda a: 2 * x2(a)),
    "d u along x_1": (d(u, x[0]), Omega, lambda a: 2 * x1(a) * x2(a)),
    "d u along x_2": (d(u, x[1]), Omega, lambda a: x1(a) ** 2),
    "second partial": (d(d(u, x[0]), x[0]), Omega, lambda a: 2 * x2(a)),
    "mixed partial": (d(d(u, x[0]), x[1]), Omega, lambda a: 2 * x1(a)),
    "d q along t": (d(q, t), Omega * I, lambda a: 2 * a["t"] * x1(a)),
    "div v": (div(v, x), Omega, lambda a: 3 * x1(a)),
    "grad v": (
        grad(v, x),
        Omega,
        lambda a: torch.stack(
            [column(2 * x1(a), 0 * x1(a)), column(x2(a), x1(a))], dim=1
        ),
    ),
    "lap v": (lap(v, x), Omega, lambda a: column(2 + 0 * x1(a), 0 * x1(a))),
    "div grad v": (div(grad(v, x), x), Omega, lambda a: column(2 + 0 * x1(a), 0 * x1(a))),
    "curl w": (
        curl(w, y),
        Space,
        lambda a: column(-2 * a["y"][:, 2:], -2 * a["y"][:, :1], -2 * a["y"][:, 1:2]),
    ),
    "component of v": (v[1], Omega, lambda a: x1(a) * x2(a)),
    "component of grad u": (grad(u, x)[1], Omega, lambda a: x1(a) ** 2),
    "row of grad v": (grad(v, x)[1], Omega, lambda a: column(x2(a), x1(a))),
    "coordinate": (Coord(x, 1) * u, Omega, lambda a: x2(a) * a["u"]),
    "sum": (u + 1, Omega, lambda a: a["u"] + 1),
    "difference": (1 - u, Omega, lambda a: 1 - a["u"]),
    "negation": (-u, Omega, lambda a: -a["u"]),
    "product": (u * u, Omega, lambda a: a["u"] ** 2),
    "power": (u**3, Omega, lambda a: a["u"] ** 3),
    "quotient": (u / 2, Omega, lambda a: a["u"] / 2),
    "sin": (sin(u), Omega, lambda a: torch.sin(a["u"])),
    "cos": (cos(u), Omega, lambda a: torch.cos(a["u"])),
    "exp": (exp(u), Omega, lambda a: torch.exp(a["u"])),
    "sin of a number": (u - sin(1.0), Omega, lambda a: a["u"] - math.sin(1.0)),
    "dot": (
        dot(grad(u, x), grad(u, x)),
        Omega,
        lambda a: (2 * x1(a) * x2(a)) ** 2 + x1(a) ** 4,
    ),
    "inner": (inner(v, v), Omega, lambda a: x1(a) ** 4 + (x1(a) * x2(a)) ** 2),
    "restriction to its own set": (Restrict(u, Omega), Omega, lambda a: a["u"]),
    "normal derivative": (
        dot(grad(u, x), Normal(Gamma)),
        Gamma,
        lambda a: NORMAL[0] * 2 * x1(a) * x2(a) + NORMAL[1] * x1(a) ** 2,
    ),
}


@pytest.mark.parametrize("case", list(VALUES), ids=list(VALUES))
def test_value_matches_the_closed_form(case):
    expr, where, exact = VALUES[case]
    at = values()
    found = evaluate(Residual(Eq(expr, 0, on=where)), at)
    torch.testing.assert_close(found, exact(at).detach(), atol=1e-4, rtol=1e-4)


p = FunctionSymbol(Variable("p", dim=3), x)

# Each case: an expression, the set it holds on, and a part of the error.
REFUSED = {
    "integral": (Integral(u, Omega), Omega, "couples distant points"),
    "mean": (Mean(u, Omega), Omega, "couples distant points"),
    "tangent": (dot(grad(u, x), Tangent(Gamma)), Gamma, "tangents"),
    "cross": (cross(w, w), Space, "not computed at points yet"),
    "trace": (tr(grad(v, x)), Omega, "not computed at points yet"),
    "transpose": (transpose(grad(v, x)), Omega, "not computed at points yet"),
    "symmetric part": (sym(grad(v, x)), Omega, "not computed at points yet"),
    "normal of another set": (dot(grad(u, x), Normal(Gamma)), Omega, "is the normal of"),
    "restriction to another set": (Restrict(u, Gamma), Omega, "takes values on"),
    "vector constant": (v - Const((1.0, 2.0)), Omega, "vector and matrix constants"),
    "derivative along a product": (grad(q, x * t), Omega * I, "along the product"),
    "gradient along a component": (grad(u, x[0]), Omega, "along the component"),
    "partial derivative of a vector": (d(v, x[0]), Omega, "per component"),
    "laplacian of a vector of another length": (lap(p, x), Omega, "per component"),
    "contraction of a matrix": (dot(grad(v, x), v), Omega, "two vectors"),
}


@pytest.mark.parametrize("case", list(REFUSED), ids=list(REFUSED))
def test_a_node_not_computed_at_points_is_refused_with_the_reason(case):
    expr, where, message = REFUSED[case]
    with pytest.raises(ValueError, match=message):
        Residual(Eq(expr, 0, on=where))
