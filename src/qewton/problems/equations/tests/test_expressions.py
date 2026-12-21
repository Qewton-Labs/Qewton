"""Building expressions: leaves, operators, wrappers, shapes and structure."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, A
import pytest

from qewton.config.variables import TimeVariable, Variable
from qewton.problems.equations.expressions import (
    OPS,
    Apply,
    AxisError,
    Const,
    Coord,
    FunctionSymbol,
    Index,
    Integral,
    Jump,
    Mean,
    Normal,
    OperatorRegistry,
    Restrict,
    ScalarFunction,
    ShapeError,
    Shift,
    Tangent,
    as_expr,
    cross,
    curl,
    d,
    div,
    dot,
    grad,
    inner,
    lap,
    sin,
    sym,
    tangential,
    tr,
    transpose,
)
from qewton.problems.equations.expressions.operators import add, mul, neg, power, sub
from qewton.problems.equations.geometry import (
    Boundary,
    Domain,
    Interface,
    Part,
    Slice,
)

x = Variable("x", dim=2)
y = Variable("y", dim=3)
t = TimeVariable()
Omega = Domain("Omega", ambient=x)
I = Domain("I", ambient=t)
dOmega = Boundary(Omega)
left, right = Part("left", Omega), Part("right", Omega)

u = FunctionSymbol(Variable("u", dim=1), x * t)
f = FunctionSymbol(Variable("f", dim=1), x)
v = FunctionSymbol(Variable("v", dim=2), x)
w = FunctionSymbol(Variable("w", dim=3), y)
A = FunctionSymbol(Variable("A", dim=(2, 2)), x)
nu = FunctionSymbol(Variable("nu", dim=1), None)


class TestFunctionSymbol:
    def test_symbols_are_different_functions_even_if_named_alike(self):
        other = FunctionSymbol(Variable("u", dim=1), x * t)
        assert u == u and u != other  # pylint: disable=comparison-with-itself
        assert len({u, u, other}) == 2

    def test_the_output_dim_gives_the_shape(self):
        assert (nu.shape, v.shape, A.shape) == ((), (2,), (2, 2))

    @pytest.mark.parametrize("dim", [None, 0, (2, 0)])
    def test_an_output_dim_is_needed(self, dim):
        with pytest.raises(ValueError, match="output dim"):
            FunctionSymbol(Variable("u", dim=dim), x)

    def test_the_inputs_are_its_coordinates(self):
        assert u.free_coordinates == {x, t}
        assert nu.free_coordinates == frozenset()
        assert FunctionSymbol(Variable("g", dim=1), x[0]).free_coordinates == {x}

    def test_the_inputs_are_coordinates(self):
        with pytest.raises(TypeError):
            FunctionSymbol(Variable("u", dim=1), "x")
        with pytest.raises(ValueError):
            FunctionSymbol(Variable("u", dim=1), Variable("A", dim=(2, 2)))


class TestLeaves:
    def test_a_component_variable_is_stored_as_its_coordinate(self):
        assert Coord(x[1], 0) == Coord(x, 1)
        assert Coord(x, 1).free_coordinates == {x}

    def test_a_coordinate_component_must_exist(self):
        with pytest.raises(ValueError, match="out of range"):
            Coord(x, 2)
        with pytest.raises(ValueError, match="product"):
            Coord(x * t, 0)

    def test_constants_compare_by_value(self):
        assert Const(1) == Const(1.0)
        assert Const([1, 2]).value == (1.0, 2.0)
        assert Const([[1, 0], [0, 1]]) == Const.identity(2)
        assert Const.identity(2).shape == (2, 2)

    @pytest.mark.parametrize("bad", [[[1], [1, 2]], [], "1", True])
    def test_a_constant_is_a_rectangle_of_numbers(self, bad):
        with pytest.raises((TypeError, ValueError)):
            Const(bad)

    def test_numbers_and_one_dimensional_coordinates_are_expressions(self):
        assert as_expr(2) == Const(2)
        assert as_expr(t) == Coord(t, 0)
        assert as_expr(x[0]) == Coord(x, 0)
        with pytest.raises(TypeError, match="components"):
            as_expr(x)

    def test_a_normal_lives_on_a_boundary_or_interface(self):
        assert Normal(dOmega).shape == (2,)
        assert Normal(Interface(left, right)).free_coordinates == {x}
        with pytest.raises(ValueError, match="boundary"):
            Normal(Omega)
        with pytest.raises(ShapeError, match="one coordinate"):
            Normal(Boundary(Omega * I))

    def test_a_tangent_exists_in_two_dimensions_only(self):
        assert Tangent(dOmega).shape == (2,)
        with pytest.raises(ShapeError, match="two-dimensional"):
            Tangent(Boundary(Domain("Y", ambient=y)))
        assert Tangent(dOmega) != Normal(dOmega)


class TestApply:
    def test_calling_an_operator_builds_its_expression(self):
        assert grad(u, x) == Apply(OPS["grad"], (u,), x)
        assert add(u, 1) == Apply(add, (u, Const(1)))

    def test_the_number_of_operands_is_checked(self):
        with pytest.raises(ValueError, match="takes 2 operands"):
            Apply(add, (u,))

    def test_a_derivative_needs_its_coordinates_and_nothing_else_takes_them(self):
        with pytest.raises(ValueError, match="needs the coordinates"):
            grad(u)
        with pytest.raises(ValueError, match="takes no coordinates"):
            Apply(add, (u, f), x)
        with pytest.raises(ValueError):
            grad(u, Variable("A", dim=(2, 2)))

    def test_a_derivative_along_a_coordinate_the_operand_lacks_is_refused(self):
        with pytest.raises(AxisError, match="does not depend on t"):
            d(f, t)
        assert d(f, x[0]).along_coordinates == {x}

    def test_python_operators_build_expressions(self):
        assert u + 1 == add(u, 1) and 1 + u == add(1, u)
        assert u - f == sub(u, f) and 1 - u == sub(1, u)
        assert 2 * u == mul(2, u) and -u == neg(u)
        assert u / nu == mul(u, power(nu, -1))
        assert 1 / u == mul(1, power(u, -1))
        assert u**2 == power(u, 2)

    def test_indexing_takes_components(self):
        assert v[0] == Index(v, 0)
        assert A[0, 1] == A[0][1]
        assert A[0].shape == (2,) and A[0, 1].shape == ()

    def test_expressions_are_not_iterable(self):
        with pytest.raises(TypeError):
            iter(v)


class TestShapes:
    @pytest.mark.parametrize(
        "expr, shape",
        [
            (v + 1, (2,)),
            (nu * v, (2,)),
            (dot(v, v), ()),
            (dot(A, v), (2,)),
            (dot(A, A), (2, 2)),
            (inner(A, A), ()),
            (cross(w, w), (3,)),
            (tangential(v, Normal(dOmega)), (2,)),
            (transpose(A), (2, 2)),
            (tr(A), ()),
            (sym(A), (2, 2)),
            (sin(u), ()),
            (d(v, x[0]), (2,)),
            (grad(u, x), (2,)),
            (grad(u, x * t), (3,)),
            (grad(v, x), (2, 2)),
            (div(v, x), ()),
            (div(A, x), (2,)),
            (curl(w, y), (3,)),
            (lap(v, x), (2,)),
        ],
    )
    def test_operators_give_their_result_shape(self, expr, shape):
        assert expr.shape == shape

    @pytest.mark.parametrize(
        "build",
        [
            lambda: v + w,
            lambda: v * v,
            lambda: dot(u, v),
            lambda: dot(v, w),
            lambda: inner(v, A),
            lambda: cross(v, v),
            lambda: transpose(v),
            lambda: tr(FunctionSymbol(Variable("B", dim=(2, 3)), x)),
            lambda: sin(v),
            lambda: v**2,
            lambda: d(u, x),
            lambda: div(u, x),
            lambda: div(w, x),
            lambda: curl(v, x),
            lambda: v[2],
            lambda: u[0],
        ],
    )
    def test_shapes_that_do_not_fit_raise_at_once(self, build):
        with pytest.raises(ShapeError):
            build()

    def test_the_error_names_the_expression(self):
        with pytest.raises(ShapeError, match=r"In dot\(u, v\)"):
            dot(u, v)


class TestWrappers:
    def test_a_slice_removes_its_coordinate(self):
        assert Restrict(u, Slice(t, 0)).free_coordinates == {x}
        assert Restrict(u, dOmega).free_coordinates == {x, t}

    def test_an_integral_removes_the_coordinates_of_its_set(self):
        assert Integral(u, Omega).free_coordinates == {t}
        assert Mean(u, Omega * I).free_coordinates == frozenset()

    def test_a_shift_moves_a_coordinate_by_a_constant(self):
        assert Shift(u, t, -1).offset == Const(-1)
        assert Shift(v, x, (1, 0)).shape == (2,)
        assert Shift(u, t, nu).free_coordinates == {x, t}

    def test_a_shift_offset_fits_its_axis(self):
        with pytest.raises(ShapeError, match="needs shape"):
            Shift(v, x, 1)
        with pytest.raises(ValueError, match="cannot vary"):
            Shift(u, t, Coord(x, 0))
        with pytest.raises(AxisError, match="Cannot shift"):
            Shift(f, t, 1)

    def test_a_jump_is_taken_across_an_interface(self):
        interface = Interface(left, right)
        assert Jump(f, interface).shape == ()
        with pytest.raises(TypeError, match="interface"):
            Jump(f, dOmega)

    def test_an_index_must_be_an_integer(self):
        with pytest.raises(TypeError):
            Index(v, 0.5)


class TestStructure:
    heat = d(u, t) - div(nu * grad(u, x), x) - f

    def test_symbols_in_order_of_first_appearance(self):
        assert self.heat.symbols() == (u, nu, f)
        assert Shift(u, t, nu).symbols() == (u, nu)

    def test_walk_visits_every_node(self):
        assert sum(1 for _ in self.heat.walk()) == 10

    def test_transform_rebuilds_bottom_up(self):
        g = FunctionSymbol(Variable("g", dim=1), x)
        replaced = self.heat.transform(lambda node: g if node is f else node)
        assert replaced.symbols() == (u, nu, g)
        assert self.heat.transform(lambda node: node) is self.heat

    def test_with_children_keeps_the_coordinates(self):
        assert grad(u, x).with_children((f,)) == grad(f, x)


class TestRegistry:
    def test_the_built_in_operators_are_registered_by_name(self):
        assert OPS["grad"] is grad and OPS["lap"] is lap
        assert all(OPS[name].name == name for name in OPS)

    def test_an_operator_is_registered_once(self):
        registry = OperatorRegistry()
        tanh = registry.register(ScalarFunction("tanh"))
        assert registry["tanh"] is tanh and "tanh" not in OPS
        with pytest.raises(ValueError, match="registered already"):
            registry.register(ScalarFunction("tanh"))

    def test_a_new_operator_builds_expressions(self):
        tanh = ScalarFunction("tanh")
        assert str(tanh(u)) == "tanh(u)"
        assert tanh(u).linearity({u}) == "nonlinear"
