"""Analyses of tasks: the report, normal forms, kinds, linearity, orders,
dependencies and batching."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, I, Gamma_D
import numpy as np
import pytest

from qewton.config.axes import BatchAxes
from qewton.config.variables import TimeVariable, Variable
from qewton.geometries import Interval
from qewton.problems.equations import (
    Analysis,
    ArrayData,
    BatchingAnalysis,
    BatchMode,
    Boundary,
    Complementary,
    ConstraintKind,
    Coord,
    DependencyAnalysis,
    Domain,
    DomainData,
    Eq,
    ExpressionData,
    FunctionSymbol,
    Integral,
    Interface,
    KindAnalysis,
    Le,
    LinearityAnalysis,
    Linearity,
    Mean,
    NormalizationAnalysis,
    OrdersAnalysis,
    Part,
    Problem,
    Report,
    Shift,
    Slice,
    d,
    div,
    exp,
    grad,
    lap,
    sin,
)

x = Variable("x", dim=2)
s = Variable("s", dim=1)
t = TimeVariable()
Omega, I = Domain("Omega", ambient=x), Domain("I", ambient=t)
Omega_1, Omega_2 = Part("Omega_1", Omega), Part("Omega_2", Omega)
Gamma_D = Part("Gamma_D", Boundary(Omega))

u = FunctionSymbol(Variable("u", dim=1), x * t)
p = FunctionSymbol(Variable("p", dim=1), x)
f = FunctionSymbol(Variable("f", dim=1), x * t)
nu = FunctionSymbol(Variable("nu", dim=1), x)
u0 = FunctionSymbol(Variable("u0", dim=1), x)
k = FunctionSymbol(Variable("k", dim=1), None)
T = FunctionSymbol(Variable("T", dim=1), x * t)
v = FunctionSymbol(Variable("v", dim=2), x)
g = FunctionSymbol(Variable("g", dim=2), x)

heat = Problem(
    [
        Eq(d(u, t) - div(nu * grad(u, x), x), f, on=Omega * I),
        Eq(d(u, x[0]), 0, on=Gamma_D * I),
        Eq(u, u0, on=Omega * Slice(t, 0)),
    ]
)


def report_of(problem: Problem, unknowns=(u,), given=None, **data) -> Report:
    """The report of a task, every function neither unknown nor in `given` given as
    0."""
    given = dict(given or {})
    for symbol in problem.symbols():
        if symbol not in unknowns:
            given.setdefault(symbol, 0.0)
    return problem.task(unknowns=unknowns, given=given, **data).report


def drawn(function: FunctionSymbol, batch: BatchAxes) -> DomainData:
    """Values of a constant function drawn from [0, 1], one per instance."""
    return DomainData(Interval(function.variable, 0.0, 1.0), batch=batch)


@pytest.fixture(name="registry")
def fixture_registry():
    """The registry of analyses, restored after the test."""
    kept = dict(Analysis.registry)
    yield Analysis.registry
    Analysis.registry.clear()
    Analysis.registry.update(kept)


class TestReport:
    def test_an_analysis_is_computed_once(self):
        report = report_of(heat)
        assert report[OrdersAnalysis] is report[OrdersAnalysis]
        assert report[OrdersAnalysis].report is report

    def test_a_report_is_of_a_task(self):
        with pytest.raises(TypeError, match="Expected a Task"):
            Report(heat)

    def test_analyses_that_ask_for_each_other_are_refused(self):
        class First(Analysis, register=False):
            def __init__(self, report):
                super().__init__(report)
                _ = report[Second]

            def __str__(self) -> str:
                return ""

        class Second(Analysis, register=False):
            def __init__(self, report):
                super().__init__(report)
                _ = report[First]

            def __str__(self) -> str:
                return ""

        with pytest.raises(
            ValueError, match="ask for each other: First → Second → First"
        ):
            _ = report_of(heat)[First]

    def test_a_new_analysis_is_a_new_class(self, registry):
        class Unknowns(Analysis):
            title = "unknowns"

            def __str__(self) -> str:
                return ", ".join(str(f) for f in self.task.unknowns)

        assert registry["Unknowns"] is Unknowns
        assert str(report_of(heat)).endswith("unknowns\n  u")

    def test_a_subclass_replaces_the_analysis_it_extends(self, registry):
        class Stricter(LinearityAnalysis):
            pass

        assert "LinearityAnalysis" not in registry
        assert isinstance(report_of(heat)[LinearityAnalysis], Stricter)

    def test_the_report_lists_every_analysis(self):
        assert str(report_of(heat)) == "\n".join(
            [
                "normal forms",
                "  1. ∇_x·(nu·∇_x u) - ∂_t u + f = 0 on Omega × I",
                "  2. ∂_{x_1} u = 0 on Gamma_D × I",
                "  3. u - u0 = 0 on Omega × {t = 0}",
                "constraint kinds",
                "  bulk: 1",
                "  boundary: 2",
                "  initial: 3",
                "linearity",
                "  1. affine",
                "  2. linear",
                "  3. affine",
                "  system: affine",
                "  coefficients: nu(x)",
                "derivative orders",
                "  u: 1 in t, 2 in x",
                "  local",
                "dependencies",
                "  u: equation 1; depends on nu, f, u0",
                "batching",
                "  no batch axes",
                "coverage",
                "  complete",
                "determination",
                "  u: by its equations",
                "task kind",
                "  forward: the equations determine every unknown",
                "  single: no input of the unknowns varies",
                "pde types",
                "  1. parabolic, linear, symmetric",
            ]
        )

    def test_the_task_keeps_its_report(self):
        task = heat.task(unknowns=[u], given={nu: 1.0, f: 0.0, u0: 0.0})
        assert task.report.task is task
        assert task.report[BatchingAnalysis] is task.report[BatchingAnalysis]


class TestKinds:
    @pytest.mark.parametrize(
        "holds_on, kind",
        [
            (Omega * I, ConstraintKind.BULK),
            (Omega_1, ConstraintKind.BULK),
            (Gamma_D * I, ConstraintKind.BOUNDARY),
            (Domain("L", ambient=s) * Slice(t, 0), ConstraintKind.INITIAL),
            (Slice(s, 0), ConstraintKind.BOUNDARY),
            (Interface(Omega_1, Omega_2) * I, ConstraintKind.INTERFACE),
            (None, ConstraintKind.GLOBAL),
        ],
    )
    def test_the_set_tells_the_kind(self, holds_on, kind):
        assert ConstraintKind.of(holds_on, t) is kind

    def test_relations_are_read_in_normal_form(self):
        problem = Problem(
            [
                Eq(-lap(p, x), 1, on=Omega),
                Le(1, p, on=Omega),
                Complementary(p, -lap(p, x), on=Omega),
                Eq(Integral(p, Omega), 0),
            ]
        )
        kinds = report_of(problem, unknowns=(p,))[KindAnalysis]
        assert kinds.relations == (Eq, Le, Complementary, Eq)
        assert kinds.of_kind(ConstraintKind.BULK) == (0, 1, 2)
        assert str(kinds) == "bulk: 1, 2, 3\nglobal: 4\n≤: 2\n⊥: 3"


class TestLinearity:
    def test_terms_split_into_operator_and_source(self):
        split = report_of(heat)[LinearityAnalysis].splits[0]
        assert [str(t.expr) for t in split.source] == ["f"]
        assert len(split.operator) == 2 and split.linearity is Linearity.AFFINE

    def test_nonlinear_terms_are_named(self):
        problem = Problem([Eq(d(u, t) + u * d(u, x[0]), 0, on=Omega * I)])
        analysis = report_of(problem)[LinearityAnalysis]
        assert analysis.linearity is Linearity.NONLINEAR
        assert str(analysis.splits[0]) == "nonlinear: u·∂_{x_1} u"

    def test_a_coefficient_that_is_unknown_makes_the_problem_nonlinear(self):
        analysis = report_of(heat, unknowns=(u, nu))[LinearityAnalysis]
        assert analysis.linearity is Linearity.NONLINEAR
        assert not analysis.coefficients

    def test_terms_that_cancel_count_for_nothing(self):
        problem = Problem([Eq(d(u, t) - d(u, t) - lap(u, x), 0, on=Omega * I)])
        report = report_of(problem)
        assert report[LinearityAnalysis].linearity is Linearity.LINEAR
        assert report[OrdersAnalysis].time_order == 0


class TestOrders:
    def test_orders_are_of_the_bulk_equations(self):
        orders = report_of(heat)[OrdersAnalysis]
        assert (orders.space_order, orders.time_order) == (2, 1)
        assert orders.of(u).by_coordinate == {t: 1, x: 2}
        assert orders.orders[1][u].by_coordinate == {x: 1}

    def test_an_unknown_in_no_bulk_equation(self):
        problem = Problem([Eq(-lap(p, x), 1, on=Omega), Eq(u, 0, on=Gamma_D * I)])
        orders = report_of(problem, unknowns=(p, u))[OrdersAnalysis]
        assert str(orders).splitlines()[1] == "u: in no bulk equation"
        assert orders.space_order == 2

    @pytest.mark.parametrize(
        "term, along",
        [
            (Integral(u, Omega), {x}),
            (Mean(u, Omega * I), {x, t}),
            (Shift(u, t, -1), {t}),
            (Integral(f, Omega), set()),
            (Shift(f, t, -1), set()),
        ],
    )
    def test_integrals_and_shifts_of_unknowns_are_nonlocal(self, term, along):
        problem = Problem([Eq(d(u, t) + term, 0, on=Omega * I)])
        orders = report_of(problem)[OrdersAnalysis]
        assert orders.nonlocal_along[0] == along and orders.is_nonlocal == bool(along)

    def test_a_nonlocal_condition_leaves_the_equations_local(self):
        problem = Problem([Eq(-lap(p, x), 1, on=Omega), Eq(Integral(p, Omega), 0)])
        orders = report_of(problem, unknowns=(p,))[OrdersAnalysis]
        assert orders.nonlocal_along == (frozenset(), {x}) and not orders.is_nonlocal
        assert str(orders) == "p: 2 in x\nnonlocal: 2 along x"


one_way = Problem(
    [
        Eq(d(T, t) - lap(T, x), 0, on=Omega * I),
        Eq(d(u, t) - lap(u, x), T + f, on=Omega * I),
    ]
)


class TestDependencies:
    def test_an_equation_determines_its_unknown_of_highest_order(self):
        dependencies = report_of(heat, unknowns=(u, nu))[DependencyAnalysis]
        assert dependencies.determined_by == {u: (0,), nu: ()}
        assert dependencies.open == (nu,)
        assert dependencies.depends_on == {u: (nu, f, u0), nu: ()}
        assert str(dependencies) == "\n".join(
            ["u: equation 1; depends on nu, f, u0", "nu: open", "blocks: nu | u"]
        )

    def test_a_saddle_point_problem_is_one_block(self):
        stokes = Problem(
            [Eq(-lap(v, x) + grad(p, x), g, on=Omega), Eq(div(v, x), 0, on=Omega)]
        )
        dependencies = report_of(stokes, unknowns=(v, p))[DependencyAnalysis]
        assert dependencies.determined_by == {v: (0, 1), p: (0,)}
        assert dependencies.blocks == ((v, p),) and not dependencies.open

    def test_a_one_way_coupling_is_solved_in_order(self):
        dependencies = report_of(one_way, unknowns=(u, T))[DependencyAnalysis]
        assert dependencies.depends_on == {u: (T, f), T: ()}
        assert dependencies.blocks == ((T,), (u,))

    def test_a_condition_couples_its_unknowns(self):
        problem = Problem([*one_way.constraints, Eq(u, T, on=Gamma_D * I)])
        dependencies = report_of(problem, unknowns=(u, T))[DependencyAnalysis]
        assert dependencies.blocks == ((u, T),)

    def test_an_open_unknown_in_a_condition_depends_on_nothing(self):
        dependencies = report_of(heat, unknowns=(u, u0))[DependencyAnalysis]
        assert dependencies.open == (u0,)
        assert dependencies.depends_on == {u: (nu, f, u0), u0: ()}
        assert dependencies.blocks == ((u0,), (u,))

    def test_a_vector_unknown_with_too_few_equations_is_partly_open(self):
        problem = Problem([Eq(div(v, x), 0, on=Omega)])
        dependencies = report_of(problem, unknowns=(v,))[DependencyAnalysis]
        assert dependencies.open == (v,)
        assert str(dependencies) == "v: equation 1, partly open"

    def test_equations_on_different_sets_each_determine_the_unknown(self):
        problem = Problem(
            [Eq(-lap(p, x), 1, on=Omega_1), Eq(-2 * lap(p, x), 1, on=Omega_2)]
        )
        dependencies = report_of(problem, unknowns=(p,))[DependencyAnalysis]
        assert dependencies.determined_by == {p: (0, 1)} and not dependencies.open

    def test_an_unknown_in_no_constraint_depends_on_every_given_function(self):
        dependencies = report_of(Problem([], functions=[f, u]))[DependencyAnalysis]
        assert dependencies.depends_on == {u: (f,)}
        assert str(dependencies) == "u: open; depends on f"

    def test_an_unknown_in_no_constraint_is_open(self):
        dependencies = report_of(Problem([], functions=[u]))[DependencyAnalysis]
        assert dependencies.open == (u,) and str(dependencies) == "u: open"


class TestBatching:
    @pytest.mark.parametrize(
        "constraints, mode",
        [
            ([Eq(-lap(p, x), k, on=Omega)], BatchMode.SOURCE),
            ([Eq(-k * lap(p, x), 1, on=Omega)], BatchMode.OPERATOR_LINEAR),
            ([Eq(-exp(k) * lap(p, x), 1, on=Omega)], BatchMode.OPERATOR_NONLINEAR),
            ([Eq(-lap(p, x), 1, on=Omega), Le(k, p, on=Omega)], BatchMode.INEQUALITY),
            ([Eq(-lap(p, x), 1, on=Omega)], BatchMode.UNUSED),
        ],
    )
    def test_how_a_varying_function_enters(self, constraints, mode):
        B = BatchAxes(None)
        problem = Problem(constraints, functions=[k])
        batching = report_of(problem, unknowns=(p,), given={k: drawn(k, B)})[
            BatchingAnalysis
        ]
        assert batching.placements[k].mode is mode
        assert batching.varying == (
            {k: (B,), p: (B,)} if mode is not BatchMode.UNUSED else {k: (B,)}
        )

    def test_a_varying_source_reaches_the_unknowns_downstream(self):
        B = BatchAxes(None)
        given = {k: drawn(k, B), f: ExpressionData(k * sin(Coord(x, 0)))}
        problem = Problem(one_way.constraints, functions=[k])
        batching = report_of(problem, unknowns=(u, T), given=given)[BatchingAnalysis]
        assert batching.varying == {k: (B,), f: (B,), u: (B,)}
        assert batching.along(B) == (k, f, u)
        assert str(batching) == "\n".join(
            [
                "batch 1: instances open",
                "  k: in no constraint",
                "  f(x, t): source in 2",
                "  reaches u",
            ]
        )

    def test_an_unknown_coefficient_is_shared_by_the_instances(self):
        B = BatchAxes(None)
        given = {k: drawn(k, B), f: ExpressionData(k * sin(Coord(x, 0)))}
        observed = {u: ExpressionData(k * sin(Coord(x, 0)))}
        problem = Problem(heat.constraints, functions=[k])
        batching = report_of(problem, (u, nu), given, observed=observed)[BatchingAnalysis]
        assert nu not in batching.varying and batching.varying[u] == (B,)

    def test_an_unknown_coefficient_observed_per_instance_varies(self):
        B = BatchAxes(None)
        problem = Problem([Eq(d(u, t) - k * lap(u, x), f, on=Omega * I)])
        observed = {k: ArrayData(np.zeros((5, 1)), batch=B)}
        batching = report_of(problem, (u, k), observed=observed)[BatchingAnalysis]
        assert batching.varying == {k: (B,), u: (B,)}
        assert str(batching) == "batch 1: 5 instances\n  k: observed\n  reaches u, k"

    def test_an_unknown_without_equations_varies_with_its_own_data(self):
        B = BatchAxes(None)
        observed = {u: ExpressionData(k * sin(Coord(x, 0)))}
        problem = Problem([], functions=[k, u])
        batching = report_of(problem, given={k: drawn(k, B)}, observed=observed)[
            BatchingAnalysis
        ]
        assert batching.varying == {k: (B,), u: (B,)}
        assert str(batching).splitlines()[2:] == ["  u: observed", "  reaches u"]

    def test_observations_of_an_unknown_that_does_not_vary_are_refused(self):
        B = BatchAxes(None)
        problem = Problem(heat.constraints, functions=[k])
        observed = {u: ExpressionData(k * sin(Coord(x, 0)))}
        with pytest.raises(
            ValueError,
            match=r"The observations of u vary along the batch axes of the data of k "
            r"\(instances open\), but u does not: u depends on nu, f, u0, whose data "
            "has no batch axes",
        ):
            report_of(problem, given={k: drawn(k, B)}, observed=observed)


def test_normal_forms_keep_their_origin():
    forms = report_of(heat)[NormalizationAnalysis].forms
    assert [form.origin for form in forms] == list(heat.constraints)
