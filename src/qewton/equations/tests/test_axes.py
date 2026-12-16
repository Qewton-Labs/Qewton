import pytest

from qewton.equations import (
    AxisError,
    Boundary,
    Domain,
    Eq,
    FunctionSymbol,
    Integral,
    Normal,
    Part,
    Problem,
    Product,
    Restrict,
    Slice,
    Variable,
    dot,
    dt,
    grad,
    integral,
    lap,
    mean,
    shift,
)
from qewton.equations.fixtures import (
    delay,
    heat,
    neumann_poisson,
    periodic_poisson,
    poisson,
)
from qewton.equations.geometry import TimeVariable, coordinate_factors

x = Variable("x", dim=2)
t = TimeVariable()
y = Variable("y", dim=3)
Omega = Domain("Omega", ambient=x)
Interval = Domain("I", ambient=t)
dO = Boundary(Omega)
u = FunctionSymbol(Variable("u", dim=1), x * t)
f = FunctionSymbol(Variable("f", dim=1), None)
# A one-dimensional coordinate that is not time.
s = Variable("s", dim=1)
v = FunctionSymbol(Variable("v", dim=1), x * s)


class TestCoordinateFactors:
    def test_single_coordinate(self):
        assert coordinate_factors(x) == (x,)
        assert coordinate_factors(t) == (t,)

    def test_products_are_flattened_in_order(self):
        assert coordinate_factors(x * t) == (x, t)
        assert coordinate_factors(x * t * y) == (x, t, y)
        assert coordinate_factors(x * (t * y)) == (x, t, y)

    def test_a_component_stands_for_its_coordinate(self):
        assert coordinate_factors(x.children[0]) == (x,)
        assert x.children[1].quantity == x


class TestFreeAxes:
    def test_functions_follow_their_declared_inputs(self):
        assert u.free_coordinates == {x, t}
        assert f.free_coordinates == frozenset()

    def test_derivatives_and_arithmetic_keep_the_axes(self):
        assert (dt(u, t) - lap(u, x) + f).free_coordinates == {x, t}

    def test_coordinates_depend_on_themselves(self):
        assert (u * Coord_(t)).free_coordinates == {x, t}
        assert Coord_(x).free_coordinates == {x}

    def test_restricting_to_a_time_slice_removes_time(self):
        initial = Product((Omega, Slice(t, 0.0)))
        assert Restrict(u, initial).free_coordinates == {x}

    def test_restricting_to_a_boundary_keeps_space(self):
        assert Restrict(u, dO).free_coordinates == {x, t}

    def test_integrals_remove_the_axes_of_the_set(self):
        assert integral(u, Omega).free_coordinates == {t}
        assert mean(u, Omega).free_coordinates == {t}
        assert integral(u, Product((Omega, Interval))).free_coordinates == frozenset()

    def test_normal_lives_on_the_boundary_coordinates(self):
        assert Normal(dO).free_coordinates == {x}

    def test_shift_keeps_the_axes(self):
        assert shift(u, t, -1).free_coordinates == {x, t}


def Coord_(var):
    from qewton.equations import Coord

    return Coord(var, 0)


class TestEagerChecks:
    def test_derivative_along_an_axis_the_operand_lacks(self):
        spatial = FunctionSymbol(Variable("w", dim=1), x)
        with pytest.raises(AxisError, match="derivative is zero"):
            dt(spatial, t)
        with pytest.raises(AxisError):
            grad(f, x)

    def test_gradient_along_a_product_needs_every_factor(self):
        spatial = FunctionSymbol(Variable("w", dim=1), x)
        with pytest.raises(AxisError, match="{t}"):
            grad(spatial, x * t)

    def test_shift_along_an_axis_the_operand_lacks(self):
        spatial = FunctionSymbol(Variable("w", dim=1), x)
        with pytest.raises(AxisError, match="shift"):
            shift(spatial, t, 1)

    def test_a_derivative_after_an_integral_is_caught(self):
        with pytest.raises(AxisError):
            grad(integral(u, Omega), x)

    def test_a_derivative_of_a_restriction_to_a_slice_is_caught(self):
        initial = Product((Omega, Slice(t, 0.0)))
        with pytest.raises(AxisError):
            dt(Restrict(u, initial), t)


class TestConstraintAxes:
    def test_sides_may_use_fewer_axes_than_the_set(self):
        Problem((Eq(f, 1).on(Omega),))

    def test_a_side_may_not_use_axes_outside_the_set(self):
        w = FunctionSymbol(Variable("w", dim=1), x)
        with pytest.raises(AxisError, match="depends on {x}"):
            Problem((Eq(w, 0).on(Interval),))

    def test_only_time_is_lifted(self):
        # u(x, t) on a purely spatial set is allowed: t is a TimeVariable
        Problem((Eq(u, 0).on(Omega),))
        with pytest.raises(AxisError, match="depends on {s}"):
            Problem((Eq(v, 0).on(Omega),))

    def test_a_global_constraint_has_no_free_coordinates(self):
        Problem((Eq(mean(u, Product((Omega, Interval))), 0).on(None),))
        Problem((Eq(mean(u, Omega), 0).on(None),))  # lifted to every time
        with pytest.raises(AxisError, match="globally"):
            Problem((Eq(mean(v, Omega), 0).on(None),))
        with pytest.raises(AxisError, match="Integrate or restrict"):
            Problem((Eq(v, 0).on(None),))

    def test_initial_condition_on_a_slice(self):
        initial = Product((Omega, Slice(s, 0.0)))
        w0 = FunctionSymbol(Variable("w0", dim=1), x)
        Problem((Eq(Restrict(v, initial), w0).on(initial),))
        with pytest.raises(AxisError):
            Problem((Eq(v, w0).on(initial),))

    def test_integral_node_is_exported_for_construction(self):
        assert isinstance(integral(u, Omega), Integral)


class TestCoordinates:
    def test_poisson_uses_x_only(self):
        assert poisson().coordinates() == {Variable("x", dim=2)}

    def test_heat_uses_space_and_time(self):
        assert heat().coordinates() == {Variable("x", dim=2), Variable("t", dim=1)}

    def test_includes_derivative_and_shift_axes_and_time(self):
        assert delay().coordinates() == {Variable("t", dim=1)}
        assert periodic_poisson().coordinates() == {Variable("x", dim=2)}

    def test_global_problem(self):
        assert neumann_poisson().coordinates() == {Variable("x", dim=2)}

    def test_dot_with_normal(self):
        problem = Problem((Eq(dot(grad(Restrict(u, dO), x), Normal(dO)), 0).on(dO),))
        assert problem.coordinates() == {x, t}


@pytest.mark.parametrize(
    "make", [poisson, heat, neumann_poisson, delay, periodic_poisson]
)
def test_fixtures_pass_the_axis_checks(make):
    make()
