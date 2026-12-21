"""What expressions answer: linearity, derivative orders, expansion and text."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, A
import pytest

from qewton.config.variables import TimeVariable, Variable
from qewton.problems.equations.expressions import (
    Const,
    FunctionSymbol,
    Integral,
    Jump,
    Linearity,
    Mean,
    Normal,
    Restrict,
    Shift,
    d,
    div,
    dot,
    grad,
    lap,
    sin,
    sym,
    transpose,
)
from qewton.problems.equations.geometry import Boundary, Domain, Interface, Part

x = Variable("x", dim=2)
t = TimeVariable()
Omega = Domain("Omega", ambient=x)
left, right = Part("left", Omega), Part("right", Omega)

u = FunctionSymbol(Variable("u", dim=1), x * t)
p = FunctionSymbol(Variable("p", dim=1), x * t)
v = FunctionSymbol(Variable("v", dim=2), x)
f = FunctionSymbol(Variable("f", dim=1), x)
nu = FunctionSymbol(Variable("nu", dim=1), None)


class TestLinearity:
    @pytest.mark.parametrize(
        "expr, expected",
        [
            (f + 1, Linearity.NONE),
            (Const(0) * f, Linearity.ZERO),
            (nu * grad(u, x), Linearity.LINEAR),
            (d(u, t) - lap(u, x) - f, Linearity.AFFINE),
            (u * u, Linearity.NONLINEAR),
            (sin(u), Linearity.NONLINEAR),
            (u * Const(0), Linearity.ZERO),
            (u + p, Linearity.LINEAR),
            (Integral(u, Omega), Linearity.LINEAR),
            (Shift(u, t, -1) + 1, Linearity.AFFINE),
            (Shift(u, t, nu), Linearity.LINEAR),
        ],
    )
    def test_in_the_unknowns(self, expr, expected):
        assert expr.linearity({u, p}) is expected

    def test_a_delay_that_is_unknown_makes_a_shift_nonlinear(self):
        assert Shift(u, t, nu).linearity({u, nu}) is Linearity.NONLINEAR

    def test_a_coefficient_among_the_functions_makes_a_product_nonlinear(self):
        assert (nu * grad(u, x)).linearity({u, nu}) is Linearity.NONLINEAR

    def test_sums_combine_their_dependence(self):
        assert Linearity.NONE.plus(Linearity.LINEAR) is Linearity.AFFINE
        assert Linearity.ZERO.plus(Linearity.LINEAR) is Linearity.LINEAR
        assert Linearity.AFFINE.plus(Linearity.NONLINEAR) is Linearity.NONLINEAR


class TestDerivativeOrders:
    def test_the_heat_equation(self):
        orders = (d(u, t) - lap(u, x) - f).derivative_orders()
        assert orders[u].by_coordinate == {t: 1, x: 2}
        assert (orders[u].spatial(t), orders[u].temporal(t)) == (2, 1)
        assert orders[f].by_coordinate == {}

    def test_orders_add_up_along_a_path(self):
        orders = d(d(u, x[0]), x[1]).derivative_orders()[u]
        assert orders.along(x) == 2
        assert grad(u, x * t).derivative_orders()[u].by_coordinate == {t: 1, x: 1}

    def test_the_highest_order_over_the_occurrences(self):
        orders = (lap(u, x) + d(u, x[1])).derivative_orders()[u]
        assert orders.spatial(t) == 2


class TestExpansion:
    def test_a_laplacian_is_the_divergence_of_the_gradient(self):
        assert lap(u, x).expanded() == div(grad(u, x), x)

    def test_the_symmetric_part(self):
        A = grad(v, x)
        assert sym(A).expanded() == 0.5 * (A + transpose(A))

    def test_a_mean_is_an_integral_over_the_measure(self):
        assert Mean(u, Omega).expanded() == Integral(u, Omega) / Integral(1, Omega)

    def test_a_jump_is_the_difference_of_the_traces(self):
        interface = Interface(left, right)
        expected = Restrict(Restrict(f, right), interface) - Restrict(
            Restrict(f, left), interface
        )
        assert Jump(f, interface).expanded() == expected

    def test_a_basic_node_is_its_own_expansion(self):
        node = grad(u, x)
        assert node.expanded() is node


class TestText:
    @pytest.mark.parametrize(
        "expr, text",
        [
            (d(u, t) - div(nu * grad(u, x), x) - f, "∂_t u - ∇_x·(nu·∇_x u) - f"),
            (lap(u, x), "Δ_x u"),
            (d(f, x[0]), "∂_{x_1} f"),
            (grad(u, x * t), "∇_{(x, t)} u"),
            (u + -1, "u - 1"),
            (u + (-2) * f, "u - 2·f"),
            (u - (f + 1), "u - (f + 1)"),
            (-(u + 1), "-(u + 1)"),
            (2 * -u, "2·(-u)"),
            (u / nu, "u / nu"),
            (u / (nu * f), "u / (nu·f)"),
            (u**2, "u²"),
            ((u + 1) ** 0.5, "(u + 1)^0.5"),
            (u**-1, "u^(-1)"),
            (dot(grad(f, x), Normal(Boundary(Omega))), "dot(∇_x f, n_{∂Omega})"),
            (Restrict(f, left), "f|_{left}"),
            (Integral(f + 1, Omega), "∫_{Omega} (f + 1)"),
            (Mean(f, Omega), "mean_{Omega} f"),
            (Jump(f, Interface(left, right)), "⟦f⟧_{left | right}"),
            (Shift(u, t, -1), "u(t - 1)"),
            (Shift(u, t, nu), "u(t + nu)"),
            (Shift(v, x, (1, 0)), "v(x + (1, 0))"),
            (v[0] * 2, "v[0]·2"),
            (Const([[1, 0], [0, 1]]), "[(1, 0), (0, 1)]"),
        ],
    )
    def test_expressions_read_as_written(self, expr, text):
        assert str(expr) == text
