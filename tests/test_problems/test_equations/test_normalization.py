"""Sums of terms and the normal form of constraints."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, Gamma_D, A
import pytest

from qewton.config.variables import TimeVariable, Variable
from qewton.problems.equations import (
    Boundary,
    Complementary,
    Const,
    Domain,
    Eq,
    FunctionSymbol,
    Ge,
    Index,
    Integral,
    Interface,
    Jump,
    Le,
    Mean,
    Normal,
    NormalConstraint,
    Part,
    Restrict,
    Shift,
    Slice,
    Term,
    TermSum,
    d,
    div,
    dot,
    grad,
    inner,
    lap,
    sin,
    sym,
    transpose,
)

x = Variable("x", dim=2)
t = TimeVariable()
Omega = Domain("Omega", ambient=x)
I = Domain("I", ambient=t)
Gamma = Part("Gamma", Boundary(Omega))
left, right = Part("left", Omega), Part("right", Omega)

u = FunctionSymbol(Variable("u", dim=1), x * t)
f = FunctionSymbol(Variable("f", dim=1), x)
k = FunctionSymbol(Variable("k", dim=1), x)
nu = FunctionSymbol(Variable("nu", dim=1), None)
v = FunctionSymbol(Variable("v", dim=2), x)
w = FunctionSymbol(Variable("w", dim=2), x)
A = FunctionSymbol(Variable("A", dim=(2, 2)), x)


def normal(constraint):
    return NormalConstraint.of(constraint)


def terms(expr):
    return str(TermSum.of(expr))


class TestTerms:
    @pytest.mark.parametrize(
        "expr, text",
        [
            (2 * (u + f) - u, "2·f + u"),
            (u * (f + 1), "f·u + u"),
            ((u + 1) ** 2, "u·u + 2·u + 1"),
            (u - u, "0"),
            (0.1 * u + 0.2 * u, "0.3·u"),
            (lap(u, x), "∇_x·∇_x u"),
            (div(nu * grad(u, x), x), "nu·∇_x·∇_x u"),
            (div(k * grad(u, x), x), "∇_x·(k·∇_x u)"),
            (d(u + 3, t), "∂_t u"),
            (grad(2 * f + nu, x), "2·∇_x f"),
            (transpose(k * A), "k·transpose(A)"),
            ((v + 2 * w)[0], "v[0] + 2·w[0]"),
            (dot(nu * grad(f, x), v), "dot(∇_x f, v)·nu"),
            (inner(A, transpose(A)) - inner(transpose(A), A), "0"),
            (sym(A), "0.5·A + 0.5·transpose(A)"),
            (sin(2 * u + u), "sin(3·u)"),
            (Integral(3 * u + 2, Omega), "3·∫_{Omega} u + 2·∫_{Omega} 1"),
            (Mean(u, Omega), "(∫_{Omega} 1)^(-1)·∫_{Omega} u"),
            (Shift(nu * u, t, -1), "nu·u(t - 1)"),
            (Restrict(f * u, Slice(t, 0)), "f·u|_{{t = 0}}"),
            (
                Jump(f, Interface(left, right)),
                "-f|_{left}|_{left | right} + f|_{right}|_{left | right}",
            ),
        ],
    )
    def test_an_expression_as_a_sum_of_terms(self, expr, text):
        assert terms(expr) == text

    def test_a_factor_that_varies_along_a_shift_stays_inside(self):
        assert terms(Shift(f * u, x, (1, 0))) == "(f·u)(x + (1, 0))"

    def test_a_sum_that_broadcasts_a_scalar_keeps_the_node_whole(self):
        assert terms(grad(v + 1, x)) == "∇_x (v + 1)"

    def test_terms_keep_their_order(self):
        found = TermSum.of(f - d(u, t) + lap(u, x) + 4 + nu * u)
        assert [str(term.expr) for term in found.terms] == [
            "∇_x·∇_x u",
            "-∂_t u",
            "nu·u",
            "f",
            "4",
        ]

    def test_a_term_has_its_scalar_factors_first(self):
        term = TermSum.of(nu * grad(u, x)).leading
        assert term == Term(1.0, (grad(u, x), nu))
        assert (term.core, term.scalars, term.order) == (grad(u, x), (nu,), 1)

    def test_coefficients_are_kept_to_their_significant_digits(self):
        assert Term(0.1 + 0.2).coefficient == Term(0.3).coefficient


class TestNormalForm:
    def test_equal_problems_written_differently(self):
        space_time = Omega * I
        forms = [
            Eq(d(u, t) - div(nu * grad(u, x), x), f, on=space_time),
            Eq(d(u, t), nu * lap(u, x) + f, on=space_time),
            Eq(2 * d(u, t) - 2 * nu * lap(u, x) - 2 * f, 0, on=space_time),
            Eq(0, f + nu * div(grad(u, x), x) - d(u, t), on=space_time),
        ]
        normals = {normal(form) for form in forms}
        assert len(normals) == 1
        assert str(normals.pop()) == "nu·∇_x·∇_x u - ∂_t u + f = 0 on Omega × I"

    def test_a_coefficient_in_the_flux_or_in_front(self):
        n = Normal(Gamma)
        inside = Eq(dot(nu * grad(u, x), n), 0, on=Gamma * I)
        outside = Eq(nu * dot(grad(u, x), n), 0, on=Gamma * I)
        assert normal(inside) == normal(outside)

    def test_different_problems_stay_different(self):
        inside = Eq(-div(k * grad(u, x), x), f, on=Omega * I)
        outside = Eq(-k * lap(u, x), f, on=Omega * I)
        assert normal(inside) != normal(outside)

    def test_a_restriction_to_the_set_of_the_constraint_is_dropped(self):
        assert normal(Eq(Restrict(u, Gamma), 1, on=Gamma * I)) == normal(
            Eq(u, 1, on=Gamma * I)
        )
        initial = Restrict(u, Slice(t, 0))
        assert normal(Eq(initial, f, on=Omega * Slice(t, 0))) == normal(
            Eq(u, f, on=Omega * Slice(t, 0))
        )
        kept = normal(Eq(u - initial, 0, on=Omega * I))
        assert str(kept) == "u - u|_{{t = 0}} = 0 on Omega × I"

    def test_an_inequality_becomes_at_most_zero_scaled_positively(self):
        assert normal(Ge(u, 0, on=Omega * I)) == normal(Le(-u, 0, on=Omega * I))
        assert str(normal(Le(2 * u, 4, on=Omega * I))) == "u - 2 ≤ 0 on Omega × I"
        assert str(normal(Le(-2 * u, 4, on=Omega * I))) == "-u - 2 ≤ 0 on Omega × I"

    def test_a_complementarity_keeps_both_sides_in_order(self):
        first = normal(Complementary(u - f, 2 * u, on=Omega * I))
        second = normal(Complementary(u, u - f, on=Omega * I))
        assert first == second
        assert len(first.sides) == 2

    def test_a_trivial_constraint_is_zero(self):
        assert str(normal(Eq(u, u, on=Omega * I))) == "0 = 0 on Omega × I"

    def test_a_global_constraint(self):
        found = normal(Eq(2 * Integral(f, Omega), 0))
        assert str(found) == "∫_{Omega} f = 0 globally"

    def test_the_origin_is_kept_but_not_compared(self):
        written = Eq(d(u, t), f, on=Omega * I)
        found = normal(written)
        assert found.origin is written
        assert found == normal(Eq(d(u, t) - f, Const(0), on=Omega * I))
        assert [str(term.expr) for term in found.terms] == ["∂_t u", "-f"]

    def test_index_distributes(self):
        assert normal(Eq(Index(v + w, 0), 0, on=Omega)) == normal(
            Eq(v[0], -w[0], on=Omega)
        )
