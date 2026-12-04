import pytest

from qewton.config.variables import Variable
from qewton.equations.model.constraints import Eq
from qewton.equations.expr import api
from qewton.equations.expr.leaves import FunctionSymbol, Normal
from qewton.equations.expr.wrappers import Restrict
from qewton.equations.geometry.sets import (
    Boundary,
    Domain,
    Part,
    Partition,
    Product,
    Slice,
)
from qewton.equations.model.problem import Problem
from qewton.equations.geometry.coordinates import TimeVariable

x = Variable("x", dim=2)
t = TimeVariable()
Omega = Domain("Omega", ambient=x)
Interval = Domain("I", ambient=t)
dO = Boundary(Omega)
GD = Part("Gamma_D", dO)
GN = Part("Gamma_N", dO)
u = FunctionSymbol(Variable("u"), x)
u_xt = FunctionSymbol(Variable("u"), x * t)
f = FunctionSymbol(Variable("f"), None)
g = FunctionSymbol(Variable("g"), x)
h = FunctionSymbol(Variable("h"), x)
nu = FunctionSymbol(Variable("nu"), None)


def poisson_problem():
    """The worked example of the plan, section 8."""
    return Problem(
        constraints=(
            Eq(-api.div(nu * api.grad(u, x), x), f).on(Omega),
            Eq(Restrict(u, GD), g).on(GD),
            Eq(api.dot(Restrict(nu * api.grad(u, x), GN), Normal(dO)), h).on(GN),
        ),
        partitions=(Partition(dO, (GD, GN)),),
    )


class TestProblemStructure:
    def test_needs_a_constraint(self):
        with pytest.raises(ValueError):
            Problem(())

    def test_a_pending_constraint_is_rejected_with_a_hint(self):
        with pytest.raises(TypeError, match=r"\.on\("):
            Problem((Eq(u, 0.0),))

    def test_sequences_become_tuples(self):
        problem = Problem([Eq(u, 0.0).on(Omega)], partitions=[Partition(dO, (GD, GN))])
        assert isinstance(problem.constraints, tuple)
        assert isinstance(problem.partitions, tuple)
        assert isinstance(hash(problem), int)

    def test_partitions_must_be_partitions(self):
        with pytest.raises(TypeError):
            Problem((Eq(u, 0.0).on(Omega),), partitions=(GD,))

    def test_the_time_is_the_time_variable_in_use(self):
        assert Problem((Eq(u_xt, 0.0).on(Omega),)).time is t
        assert Problem((Eq(u, 0.0).on(Omega),)).time is None

    def test_a_time_variable_is_one_dimensional_and_named_t(self):
        assert (TimeVariable().name, TimeVariable().dim) == ("t", 1)
        assert TimeVariable("tau").name == "tau"
        with pytest.raises(TypeError):
            TimeVariable(dim=2)  # type: ignore[call-arg]

    def test_two_time_variables_are_refused(self):
        tau = TimeVariable("tau")
        w = FunctionSymbol(Variable("w", dim=1), x * tau)
        with pytest.raises(ValueError, match="one time coordinate"):
            Problem((Eq(u_xt, 0.0).on(Omega), Eq(w, 0.0).on(Omega)))

    def test_a_time_variable_used_as_a_plain_variable_is_refused(self):
        plain = FunctionSymbol(Variable("w", dim=1), x * Variable("t", dim=1))
        with pytest.raises(ValueError, match="both as a TimeVariable"):
            Problem((Eq(u_xt, 0.0).on(Omega), Eq(plain, 0.0).on(Omega)))

    def test_time_is_not_an_argument(self):
        with pytest.raises(TypeError):
            Problem((Eq(u, 0.0).on(Omega),), time=t)  # type: ignore[call-arg]

    def test_equal_problems_are_equal(self):
        assert poisson_problem() == poisson_problem()
        assert hash(poisson_problem()) == hash(poisson_problem())


class TestDerivedQueries:
    def test_symbols_are_all_functions_in_the_constraints(self):
        assert poisson_problem().symbols() == frozenset({u, f, g, h, nu})

    def test_sets_include_constraint_sets_restrictions_normals_and_partition(self):
        assert poisson_problem().sets() == frozenset({Omega, GD, GN, dO})

    def test_time_dependent_problem(self):
        heat = Problem(
            (Eq(api.dt(u_xt, t) - api.lap(u_xt, x), f).on(Product((Omega, Interval))),),
        )
        assert heat.symbols() == frozenset({u_xt, f})
        assert Product((Omega, Interval)) in heat.sets()

    def test_initial_condition_on_a_slice(self):
        initial = Eq(Restrict(u, Product((Omega, Slice(t, 0.0)))), g).on(
            Product((Omega, Slice(t, 0.0)))
        )
        assert g in Problem((initial,)).symbols()


class TestWalk:
    def test_walk_visits_every_sub_expression(self):
        nodes = list(api.div(u, x).walk())
        assert nodes[0] == api.div(u, x)
        assert u in nodes

    def test_walk_of_a_leaf_is_the_leaf(self):
        assert list(f.walk()) == [f]

    def test_symbols_are_unique_in_order_and_contains_asks_for_any(self):
        assert (nu * api.grad(u, x) + u).symbols() == (nu, u)
        assert api.grad(u, x).contains({u, g})
        assert not api.grad(u, x).contains({g})


class TestConstraintQueries:
    def test_sides_symbols_and_sets(self):
        flux = Eq(api.dot(Restrict(nu * api.grad(u, x), GN), Normal(dO)), h).on(GN)
        assert flux.sides == (flux.lhs, flux.rhs)
        assert flux.symbols() == (nu, u, h)
        assert flux.sets() == (GN, dO)

    def test_a_global_constraint_has_only_the_sets_of_its_sides(self):
        assert Eq(api.integral(g, Omega), 0).on(None).sets() == (Omega,)


def test_global_constraint_and_integral_sets():
    from qewton.equations.model.constraints import Eq

    from qewton.equations.expr.api import mean

    omega = Domain("Omega", ambient=Variable("x", dim=2))
    p = FunctionSymbol(Variable("p", dim=1), Variable("x", dim=2))
    problem = Problem(constraints=(Eq(mean(p, omega), 0).on(None),))
    assert problem.sets() == {omega}
    assert problem.symbols() == {p}
    assert "globally" in str(problem)
