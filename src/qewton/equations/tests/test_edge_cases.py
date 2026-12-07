"""Edge cases across the layers: printing, numbers, sets, tasks, analysis, compiling."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, dO
import numpy as np
import pytest

from qewton.config.variables import Variable
from qewton.equations import (
    TimeVariable,
    AnalysisContext,
    Boundary,
    ConditionKind,
    Const,
    Coord,
    Domain,
    Eq,
    FunctionSymbol,
    Interface,
    Normal,
    Part,
    Partition,
    Periodic,
    Problem,
    Range,
    Restrict,
    Slice,
    TaskError,
    d,
    dot,
    grad,
    integral,
    lap,
    learn,
    shift,
    weak_form,
)
from qewton.equations.diagnostics import Severity
from qewton.equations.expr import (
    expand,
    OPS,
    OperatorRegistry,
    ScalarFunction,
    ShapeError,
)
from qewton.equations.geometry import marker_partitions
from qewton.equations.printing import pretty
from qewton.config import Registered
from qewton.geometries.discrete.point_cloud import PointCloud

x = Variable("x", dim=2)
t = TimeVariable()
Omega = Domain("Omega", ambient=x)
dO = Boundary(Omega)
u = FunctionSymbol(Variable("u", dim=1), x)
f = FunctionSymbol(Variable("f", dim=1), x)


def messages(diagnostics, severity):
    return [d.message for d in diagnostics if d.severity is severity]


class TestPrinting:
    def test_powers_and_reciprocals_of_a_quotient_are_bracketed(self):
        ut = FunctionSymbol(Variable("w", dim=1), x * t)
        assert pretty(d(ut, t) ** 2) == "(∂w/∂t)²"
        assert pretty(1 / d(ut, t)) == "1 / (∂w/∂t)"
        assert pretty(d(d(ut, t), t)) == "∂(∂w/∂t)/∂t"

    def test_a_negative_right_operand_is_bracketed(self):
        assert pretty(u * Const(-2)) == "u·(−2)"
        assert pretty(u - (-f)) == "u − (−f)"


class TestExpressions:
    def test_a_registered_scalar_function_takes_its_name(self):
        registry = OperatorRegistry()
        tanh = registry.register(ScalarFunction(name="tanh"))
        assert tanh.arity == 1 and pretty(tanh(u)) == "tanh(u)"
        assert ScalarFunction(arity=2).arity == 2

    def test_a_component_variable_is_its_coordinate_and_index(self):
        assert Coord(x[1], 0) == Coord(x, 1)
        assert OPS.add(x[1], 0).operands[0] == Coord(x, 1)
        with pytest.raises(TypeError, match="integer component"):
            Coord(x, True)

    def test_a_shift_by_a_constant_integral_is_allowed(self):
        w = FunctionSymbol(Variable("w", dim=1), x)
        tau = integral(w, Omega)
        assert shift(u, x[0], tau).offset == tau

    def test_a_product_of_a_vector_and_a_number_is_a_shape_error(self):
        v = FunctionSymbol(Variable("v"), x)
        with pytest.raises(ShapeError, match="dot of a number"):
            expand(dot(v, Const(2)), {v}, {v: (2,)})

    def test_constants_take_numpy_numbers(self):
        assert Const(np.float32(0.5)).value == 0.5 and Const([np.int64(1), 2]).value == (
            1,
            2,
        )
        assert Const.full((2,), 1.0).value == (1.0, 1.0)
        assert Const.identity(2).value == ((1.0, 0.0), (0.0, 1.0))
        assert Const(((0, 0), (0, 0))).is_zero and not Const(1).is_zero


class TestSets:
    def test_numpy_numbers_are_numbers(self):
        left, right = Part("L", dO), Part("R", dO)
        assert Periodic(left, right, x, (np.int64(1), 0)).offset == (1, 0)
        assert Range(np.float64(0.1), np.float64(1.0)).high == 1.0

    def test_a_partition_holds_parts(self):
        part = Part("a", dO)
        assert Partition(dO, [part]).parts == (part,)
        with pytest.raises(TypeError, match="consists of parts"):
            Partition(dO, [Omega])

    def test_nested_boundary_parts_stay_on_the_boundary(self):
        inner = Part("c", Part("b", dO))
        assert inner.containing_boundary == dO and inner.on_boundary
        with pytest.raises(ValueError, match="not between boundary parts"):
            Interface(inner, Part("e", Part("b", dO)))

    def test_markers_of_a_nested_part_do_not_fail(self):
        nested = Part("a", Part("b", Omega), marker_id=5)
        assert not marker_partitions([nested])

    def test_sets_have_ascii_labels(self):
        assert dO.label == "dOmega"
        assert (Omega * Slice(t, 0.0)).label == "Omega_t0"


class TestTasks:
    problem = Problem((Eq(-lap(u, x), f).on(Omega),))

    def test_a_varying_value_needs_an_instance_axis(self):
        with pytest.raises(TaskError, match="one value per instance"):
            self.problem.task(unknown=[u], varying={f: 0.5})

    @pytest.mark.parametrize("value", [lambda p: p, "text", [[1.0, 2.0], [3.0]]])
    def test_values_that_are_not_numbers_are_refused(self, value):
        with pytest.raises(TaskError, match="value of f"):
            self.problem.task(unknown=[u], fixed={f: value})

    def test_a_point_cloud_meshes_its_domain(self):
        cloud = PointCloud(x, np.random.rand(20, 2), name="Omega")
        from qewton.equations import domain  # pylint: disable=import-outside-toplevel

        Cloud = domain(cloud)
        problem = Problem((Eq(-lap(u, x), f).on(Cloud),))
        task = problem.task(unknown=[u], fixed={f: np.zeros(20)})
        assert task.data[f].samples.shapes == {(20,)}

    def test_learning_mistakes_are_task_errors(self):
        with pytest.raises(TaskError, match="at least one output"):
            learn(inputs=[f], outputs=[])
        with pytest.raises(TypeError, match="dict from functions to sets"):
            learn(inputs=[f], outputs=[u], on=[u])

    def test_a_same_named_class_from_another_module_is_refused(self):
        class Family(Registered):
            registry: dict = {}

        Member = type("Member", (Family,), {"__module__": "one"})
        with pytest.raises(TypeError, match="already registered from one"):
            type("Member", (Family,), {"__module__": "two"})
        assert Family.registry == {"Member": Member}


class TestAnalysis:
    def test_shapes_follow_from_an_equation(self):
        v = FunctionSymbol(Variable("v", dim=2), x)
        w = FunctionSymbol(Variable("w"), x)
        ctx = AnalysisContext(Problem((Eq(w, v).on(Omega),)).task(unknown=[w]))
        assert ctx.inference.shapes[w] == (2,)

    def test_a_varying_function_in_no_constraint_is_reported(self):
        k = FunctionSymbol(Variable("k", dim=1), None)
        problem = Problem((Eq(-lap(u, x), f).on(Omega),), functions=(k,))
        ctx = AnalysisContext(problem.task(unknown=[u], varying={k: np.ones(3)}))
        assert any(
            "k varies but occurs" in m
            for m in messages(ctx.diagnostics, Severity.WARNING)
        )

    def test_a_condition_belongs_to_one_unknown_everywhere(self):
        velocity = FunctionSymbol(Variable("v", dim=2), x)
        p = FunctionSymbol(Variable("p", dim=1), x)
        problem = Problem(
            (
                Eq(-lap(velocity, x) + grad(p, x), 0).on(Omega),
                Eq(OPS.div(velocity, x), 0).on(Omega),
                Eq(Restrict(p, dO), dot(Restrict(velocity, dO), Normal(dO))).on(dO),
            )
        )
        ctx = AnalysisContext(problem.task(unknown=[velocity, p]))
        (item,) = ctx.classification.conditions
        assert ctx.constraint_unknowns[item.row.constraint_index] == item.unknown

    def test_an_initial_condition_belongs_to_the_highest_time_order(self):
        y = Variable("y", dim=1)
        Line, I = Domain("L", ambient=y), Domain("I", ambient=t)
        start = Line * Slice(t, 0.0)
        a = FunctionSymbol(Variable("a", dim=1), y * t)
        b = FunctionSymbol(Variable("b", dim=1), y * t)
        problem = Problem(
            (
                Eq(d(a, t) - lap(a, y), b).on(Line * I),
                Eq(d(b, t), lap(b, y)).on(Line * I),
                Eq(Restrict(b, start), Restrict(d(a, t), start)).on(start),
            ),
        )
        ctx = AnalysisContext(problem.task(unknown=[a, b]))
        assert ctx.constraint_unknowns[2] == a
        initial = [
            i for i in ctx.classification.conditions if i.row.constraint_index == 2
        ]
        assert initial[0].unknown == a

    def test_a_boundary_without_conditions_is_counted(self):
        ctx = AnalysisContext(Problem((Eq(-lap(u, x), f).on(Omega),)).task(unknown=[u]))
        assert [f.value for f in ctx.classification.counts] == [(0, 1)]
        assert ctx.classification.missing_conditions == 1
        found = messages(ctx.classification.diagnostics, Severity.WARNING)
        assert any("No boundary conditions" in m for m in found)

    def test_a_surplus_does_not_hide_a_deficit(self):
        w = FunctionSymbol(Variable("w", dim=1), x)
        problem = Problem(
            (
                Eq(-lap(u, x), f).on(Omega),
                Eq(-lap(w, x), f).on(Omega),
                Eq(Restrict(u, dO), 0).on(dO),
                Eq(Restrict(u, dO), 1).on(dO),
            )
        )
        ctx = AnalysisContext(problem.task(unknown=[u, w]))
        assert [f.value for f in ctx.classification.counts] == [(2, 2)]
        assert ctx.classification.missing_conditions == 1

    def test_a_condition_on_data_only(self):
        g = FunctionSymbol(Variable("g", dim=1), x)
        problem = Problem(
            (
                Eq(-lap(u, x), f).on(Omega),
                Eq(Restrict(u, dO), 0).on(dO),
                Eq(Restrict(g, dO), 0).on(dO),
            )
        )
        task = problem.task(unknown=[u])
        kinds = AnalysisContext(task).classification.condition_kind_of
        assert kinds[2] is ConditionKind.DATA
        weak = weak_form(task)
        assert problem.constraints[2] not in weak.essential
        assert any("data only" in m for m in messages(weak.diagnostics, Severity.INFO))

    def test_a_stationary_transport_needs_inflow_data(self):
        a = FunctionSymbol(Variable("a", dim=2), None)
        problem = Problem((Eq(dot(a, grad(u, x)), f).on(Omega),))
        ctx = AnalysisContext(problem.task(unknown=[u]))
        found = messages(ctx.classification.diagnostics, Severity.WARNING)
        assert any("Transport equation for u without inflow" in m for m in found)
