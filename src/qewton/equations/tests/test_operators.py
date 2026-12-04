import pytest

from qewton.config.variables import Variable
from qewton.equations.expr.apply import Apply
from qewton.equations.expr.leaves import Const, Coord, FunctionSymbol
from qewton.equations.expr.api import identity, sym, tr
from qewton.equations.expr.ops import (
    OPS,
    OpLinearity,
    OperatorRegistry,
    ScalarFunction,
    ShapeError,
    Sum,
)
from qewton.equations.geometry.coordinates import TimeVariable

x = Variable("x", dim=2)
t = TimeVariable()
y3 = Variable("y", dim=3)
u = FunctionSymbol(Variable("u"), x)
v = FunctionSymbol(Variable("v"), x)
nu = FunctionSymbol(Variable("nu"), None)


class TestRegistry:
    def test_known_operators_are_registered(self):
        names = ["add", "sub", "neg", "mul", "dot", "inner", "pow", "exp", "sin", "cos"]
        names += ["d", "grad", "div", "curl", "lap"]
        assert all(name in OPS for name in names)

    def test_each_built_in_operator_is_the_attribute_of_its_name(self):
        for name, spec in OPS.items():
            assert spec.name == name
            assert getattr(OPS, name) is spec

    def test_names_are_unique(self):
        with pytest.raises(ValueError, match="already registered"):
            OPS.register(Sum(name="add"))

    def test_an_operator_needs_a_name_that_is_free(self):
        registry = OperatorRegistry()
        with pytest.raises(ValueError, match="needs a name"):
            registry.register(ScalarFunction())
        with pytest.raises(ValueError, match="cannot name"):
            registry.register(ScalarFunction(name="register"))

    def test_calling_an_operator_builds_its_expression(self):
        assert OPS.grad(u, x) == Apply(OPS.grad, (u, x))
        assert OPS.add(u, 1) == Apply(OPS.add, (u, Const(1)))

    def test_a_registered_operator_is_found_by_name_and_attribute(self):
        registry = OperatorRegistry()
        tanh = registry.register(ScalarFunction(name="tanh"))
        assert registry["tanh"] is tanh
        assert registry.tanh is tanh  # pylint: disable=no-member
        assert "tanh" in registry and "tanh" not in OPS

    def test_a_built_in_operator_takes_its_attribute_name(self):
        unnamed = Sum()
        unnamed.__set_name__(OperatorRegistry, "plus")
        assert unnamed.name == "plus"
        with pytest.raises(ValueError, match="is defined as"):
            Sum(name="add").__set_name__(OperatorRegistry, "plus")

    def test_orders_count_derivatives(self):
        assert OPS.add.order == 0
        assert OPS.grad.order == 1
        assert OPS.lap.order == 2

    def test_linearity_labels(self):
        assert OPS.grad.linearity == "linear"
        assert OPS.mul.linearity == "multilinear"
        assert OPS.sin.linearity == "nonlinear"


class TestShapeRules:
    def test_elementwise_broadcasts_scalars(self):
        assert OPS.add.result_shape(((2,), ()), None) == (2,)
        assert OPS.add.result_shape(((), (2,)), None) == (2,)

    def test_elementwise_rejects_different_shapes(self):
        with pytest.raises(ShapeError):
            OPS.add.result_shape(((2,), (3,)), None)

    def test_mul_needs_one_scalar(self):
        assert OPS.mul.result_shape(((), (2,)), None) == (2,)
        with pytest.raises(ShapeError):
            OPS.mul.result_shape(((2,), (2,)), None)

    def test_dot_of_vectors_is_a_scalar(self):
        assert OPS.dot.result_shape(((2,), (2,)), None) == ()
        with pytest.raises(ShapeError):
            OPS.dot.result_shape(((2,), (3,)), None)

    def test_dot_contracts_matrices_with_vectors_and_matrices(self):
        assert OPS.dot.result_shape(((2, 2), (2,)), None) == (2,)
        assert OPS.dot.result_shape(((2,), (2, 2)), None) == (2,)
        assert OPS.dot.result_shape(((2, 2), (2, 2)), None) == (2, 2)
        with pytest.raises(ShapeError):
            OPS.dot.result_shape(((2, 3), (2,)), None)

    def test_dot_needs_non_scalars(self):
        with pytest.raises(ShapeError):
            OPS.dot.result_shape(((), (2,)), None)

    def test_inner_contracts_equal_shapes(self):
        assert OPS.inner.result_shape(((2, 2), (2, 2)), None) == ()
        with pytest.raises(ShapeError):
            OPS.inner.result_shape(((2,), (3,)), None)

    def test_scalar_functions_need_scalars(self):
        assert OPS.sin.result_shape(((),), None) == ()
        assert OPS.pow.result_shape(((), ()), None) == ()
        with pytest.raises(ShapeError):
            OPS.sin.result_shape(((2,),), None)

    def test_partial_needs_a_single_coordinate(self):
        assert OPS.d.result_shape(((),), t) == ()
        assert OPS.d.result_shape(((2,),), t) == (2,)
        with pytest.raises(ShapeError):
            OPS.d.result_shape(((),), x)

    def test_gradient_appends_the_total_dimension(self):
        assert OPS.grad.result_shape(((),), x) == (2,)
        assert OPS.grad.result_shape(((2,),), x) == (2, 2)
        assert OPS.grad.result_shape(((),), x * t) == (3,)

    def test_divergence_contracts_the_last_axis(self):
        assert OPS.div.result_shape(((2,),), x) == ()
        assert OPS.div.result_shape(((2, 2),), x) == (2,)
        with pytest.raises(ShapeError):
            OPS.div.result_shape(((),), x)
        with pytest.raises(ShapeError):
            OPS.div.result_shape(((3,),), x)

    def test_curl_of_a_3d_vector(self):
        assert OPS.curl.result_shape(((3,),), y3) == (3,)
        with pytest.raises(ShapeError):
            OPS.curl.result_shape(((2,),), x)

    def test_laplacian_keeps_the_shape(self):
        assert OPS.lap.result_shape(((2,),), x) == (2,)


class TestApply:
    def test_builds_from_expression_arguments(self):
        assert Apply(OPS.add, (u, Const(1.0))).args[1] == Const(1.0)

    def test_wrong_number_of_arguments_is_rejected(self):
        with pytest.raises(ValueError):
            Apply(OPS.add, (u,))

    def test_derivative_needs_its_axes(self):
        with pytest.raises(ValueError):
            Apply(OPS.grad, (u,))

    def test_axes_must_be_coordinates(self):
        with pytest.raises(ValueError):
            Apply(OPS.grad, (u, Const(1.0)))

    def test_axes_are_not_allowed_for_pointwise_operators(self):
        with pytest.raises(ValueError):
            Apply(OPS.add, (u, v, x))

    def test_coordinate_is_not_an_expression_argument(self):
        with pytest.raises(TypeError):
            Apply(OPS.add, (u, x))

    def test_same_arguments_are_equal(self):
        assert Apply(OPS.grad, (u, x)) == Apply(OPS.grad, (u, x))

    def test_argument_order_matters(self):
        assert Apply(OPS.add, (u, v)) != Apply(OPS.add, (v, u))

    def test_applications_are_hashable(self):
        assert hash(Apply(OPS.grad, (u, x))) == hash(Apply(OPS.grad, (u, x)))


class TestOverloads:
    def test_expression_plus_number(self):
        assert u + 1 == Apply(OPS.add, (u, Const(1)))

    def test_number_plus_expression(self):
        assert 1 + u == Apply(OPS.add, (Const(1), u))

    def test_subtraction_keeps_order(self):
        assert u - v == Apply(OPS.sub, (u, v))
        assert 1 - u == Apply(OPS.sub, (Const(1), u))

    def test_negation(self):
        assert -u == Apply(OPS.neg, (u,))

    def test_multiplication_by_number(self):
        assert 2 * u == Apply(OPS.mul, (Const(2), u))
        assert u * 2 == Apply(OPS.mul, (u, Const(2)))

    def test_division_is_multiplication_by_a_power_of_minus_one(self):
        assert u / 2 == Apply(OPS.mul, (u, Apply(OPS.pow, (Const(2), Const(-1)))))
        assert 1 / u == Apply(OPS.mul, (Const(1), Apply(OPS.pow, (u, Const(-1)))))

    def test_powers(self):
        assert u**2 == Apply(OPS.pow, (u, Const(2)))
        assert 2**u == Apply(OPS.pow, (Const(2), u))

    def test_strings_and_booleans_are_not_expressions(self):
        with pytest.raises(TypeError):
            u + "a"
        with pytest.raises(TypeError):
            u + True

    def test_equal_expressions_are_equal(self):
        assert (u + 1) == (u + 1)

    def test_the_first_term_of_the_worked_example(self):
        """-div(nu * grad(u, x), x) built from the registry."""
        flux = nu * Apply(OPS.grad, (u, x))
        term = -Apply(OPS.div, (flux, x))
        assert term == Apply(OPS.neg, (Apply(OPS.div, (flux, x)),))


class TestCoordinateOperands:
    def test_one_dimensional_coordinate_on_the_left(self):
        assert t * u == Apply(OPS.mul, (Coord(t, 0), u))

    def test_one_dimensional_coordinate_on_the_right(self):
        assert u * t == Apply(OPS.mul, (u, Coord(t, 0)))

    def test_coordinate_plus_expression(self):
        assert t + u == Apply(OPS.add, (Coord(t, 0), u))

    def test_multi_component_coordinate_needs_a_component(self):
        with pytest.raises(TypeError):
            x * u

    def test_coordinate_products_are_still_variables(self):
        product = x * t
        assert isinstance(product, Variable)
        assert product.dim == 3
        assert x + t == x * t


class TestTensorOperators:
    """transpose, tr, cross and the helpers sym and identity built on them."""

    m = FunctionSymbol(Variable("m", dim=(2, 3)), x)
    a = FunctionSymbol(Variable("a", dim=3), y3)
    s = FunctionSymbol(Variable("s", dim=1), x)

    def test_registered(self):
        assert all(name in OPS for name in ("transpose", "tr", "cross"))

    def test_transpose_swaps_the_axes(self):
        assert OPS.transpose(self.m).shape == (3, 2)

    def test_transpose_needs_a_matrix(self):
        with pytest.raises(ShapeError):
            _ = OPS.transpose(OPS.grad(self.s, x)).shape

    def test_trace_of_a_square_matrix_is_a_scalar(self):
        assert OPS.tr(OPS.grad(OPS.grad(self.s, x), x)).shape == ()

    def test_trace_needs_a_square_matrix(self):
        with pytest.raises(ShapeError):
            _ = OPS.tr(self.m).shape

    def test_cross_of_3_vectors(self):
        assert OPS.cross(self.a, self.a).shape == (3,)

    def test_cross_rejects_2_vectors(self):
        with pytest.raises(ShapeError):
            _ = OPS.cross(OPS.grad(self.s, x), OPS.grad(self.s, x)).shape

    def test_linearity(self):
        assert OPS.transpose.linearity is OpLinearity.LINEAR
        assert OPS.tr.linearity is OpLinearity.LINEAR
        assert OPS.cross.linearity is OpLinearity.MULTILINEAR

    def test_sym_and_identity_build_a_strain_stress(self):
        w = FunctionSymbol(Variable("w", dim=3), y3)
        strain = sym(OPS.grad(w, y3))
        stress = 2 * strain + tr(strain) * identity(3)
        assert stress.shape == (3, 3)
        assert OPS.div(stress, y3).shape == (3,)

    def test_identity_is_a_constant(self):
        assert identity(2) == Const(((1.0, 0.0), (0.0, 1.0)))
