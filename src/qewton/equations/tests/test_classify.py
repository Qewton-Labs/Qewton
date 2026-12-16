import pytest

from qewton.equations import (
    Boundary,
    CountScope,
    Domain,
    Eq,
    FunctionSymbol,
    Problem,
    Restrict,
    Variable,
    d,
    fixtures,
    lap,
)
from qewton.equations.analysis import (
    AnalysisContext,
    ConditionKind,
    EquationType,
    Inequality,
    PdeType,
    FunctionSpace,
)
from qewton.equations.analysis.classification.equations import pde_type

UNKNOWNS = {
    "poisson": ("u",),
    "heat": ("w",),
    "wave": ("w",),
    "advection": ("u",),
    "obstacle": ("u",),
    "delay": ("u",),
    "neumann_poisson": ("p",),
    "periodic_poisson": ("u",),
    "stokes": ("u", "p"),
}


def run(name):
    problem = getattr(fixtures, name)()
    unknown = [s for s in problem.symbols() if s.variable.name in UNKNOWNS[name]]
    return AnalysisContext(problem.task(unknown=unknown)).classification


def kinds(facts):
    return [f.value for f in facts]


def spaces(result):
    return {str(s.variable.name): v for s, v in result.space_of.items()}


@pytest.mark.parametrize(
    "name, expected",
    [
        ("poisson", PdeType.ELLIPTIC),
        ("heat", PdeType.PARABOLIC),
        ("wave", PdeType.HYPERBOLIC_WAVE),
        ("advection", PdeType.HYPERBOLIC_TRANSPORT),
        ("obstacle", PdeType.ELLIPTIC),
        ("delay", PdeType.ODE),
        ("neumann_poisson", PdeType.ELLIPTIC),
        ("periodic_poisson", PdeType.ELLIPTIC),
        ("stokes", PdeType.SADDLE_POINT),
    ],
)
def test_block_types(name, expected):
    assert run(name).pde_types == {expected}


def test_pde_type_table():
    assert pde_type(0, 0) is PdeType.ALGEBRAIC
    assert pde_type(3, 0) is PdeType.ODE
    assert pde_type(0, 2) is PdeType.ELLIPTIC
    assert pde_type(0, 4) is PdeType.ELLIPTIC  # biharmonic
    assert pde_type(1, 4) is PdeType.PARABOLIC  # Cahn-Hilliard
    assert pde_type(2, 4) is PdeType.DISPERSIVE  # beam
    assert pde_type(1, 3) is PdeType.DISPERSIVE  # KdV
    assert pde_type(0, 3) is PdeType.UNCLASSIFIED


def test_stokes_equations_and_multiplier():
    result = run("stokes")
    assert kinds(result.equations) == [PdeType.ELLIPTIC, PdeType.FIRST_ORDER_STATIONARY]
    assert "p only appears" in result.blocks[0].why


def test_obstacle_has_a_relation_fact():
    result = run("obstacle")
    assert [type(f) for f in result.equations] == [EquationType]
    assert [type(f) for f in result.relations] == [Inequality]


def test_condition_kinds():
    assert kinds(run("poisson").conditions)[:2] == [
        ConditionKind.DIRICHLET,
        ConditionKind.NEUMANN,
    ]
    assert set(kinds(run("heat").conditions)) == {ConditionKind.INITIAL}
    assert kinds(run("wave").conditions) == [
        ConditionKind.DIRICHLET,
        ConditionKind.INITIAL,
        ConditionKind.INITIAL,
    ]
    assert kinds(run("periodic_poisson").conditions) == [ConditionKind.PERIODIC]
    assert ConditionKind.GLOBAL in kinds(run("neumann_poisson").conditions)
    assert kinds(run("delay").conditions) == [ConditionKind.INITIAL]


def test_neumann_condition_is_neumann():
    assert ConditionKind.NEUMANN in kinds(run("neumann_poisson").conditions)


@pytest.mark.parametrize("name", ["poisson", "wave", "delay", "periodic_poisson"])
def test_complete_problems_have_balanced_counts(name):
    result = run(name)
    assert result.counts
    assert all(f.value[0] == f.value[1] for f in result.counts)
    assert not [d for d in result.diagnostics if d.severity.value == "warning"]


def test_wave_needs_two_initial_conditions():
    initial = [f for f in run("wave").counts if f.scope is CountScope.INITIAL]
    assert [f.subject for f in initial] == ["w, order 0", "w, order 1"]


def test_stokes_warns_about_missing_boundary_conditions():
    messages = [str(d) for d in run("stokes").diagnostics]
    assert any("No boundary conditions" in m for m in messages)


def test_advection_notes_the_inflow():
    messages = [str(d) for d in run("advection").diagnostics]
    assert any("flow enters" in m for m in messages)


def test_function_spaces():
    assert spaces(run("stokes")) == {"u": FunctionSpace.H1, "p": FunctionSpace.L2}
    for name in ("poisson", "wave", "advection"):
        assert set(spaces(run(name)).values()) == {FunctionSpace.H1}


class TestSpatialOrderOfMixedDerivatives:
    """The spatial order of an equation counts every spatial derivative on the path
    to an unknown, along any coordinates: u_ab is second order on A × B."""

    a, b = Variable("a", dim=1), Variable("b", dim=1)
    domain = Domain("A", ambient=a) * Domain("B", ambient=b)
    u = FunctionSymbol(Variable("u", dim=1), a * b)

    def classify(self, lhs):
        problem = Problem((Eq(lhs, 0).on(self.domain),))
        return AnalysisContext(problem.task(unknown=[self.u])).classification

    def test_a_mixed_derivative_is_second_order_without_transport(self):
        result = self.classify(d(d(self.u, self.a), self.b))
        assert result.space_order == 2
        assert not any("Transport" in str(n) for n in result.diagnostics)

    def test_separate_derivatives_do_not_add_up(self):
        result = self.classify(d(d(self.u, self.a), self.a) + d(self.u, self.b))
        assert result.space_order == 2


def test_report_prints_every_section():
    text = str(run("stokes"))
    for title in ("equations:", "blocks:", "function spaces:"):
        assert title in text


def test_equations_on_subdomains_are_bulk_equations():
    from qewton.config.variables import Variable
    from qewton.equations import (
        Boundary,
        Domain,
        Eq,
        FunctionSymbol,
        Part,
        Partition,
        Problem,
        lap,
    )

    x = Variable("x", dim=2)
    omega = Domain("Omega", ambient=x)
    inner, outer = Part("Inner", omega), Part("Outer", omega)
    u = FunctionSymbol(Variable("u", dim=1), x)
    f = FunctionSymbol(Variable("f", dim=1), x)
    g = FunctionSymbol(Variable("g", dim=1), x)
    problem = Problem(
        constraints=(
            Eq(-lap(u, x), f).on(inner),
            Eq(u - lap(u, x), f).on(outer),
            Eq(u, g).on(Boundary(omega)),
        ),
        partitions=(Partition(omega, (inner, outer)),),
    )
    result = AnalysisContext(problem.task(unknown=[u])).classification
    assert kinds(result.equations) == [PdeType.ELLIPTIC] * 2
    assert kinds(result.conditions) == [ConditionKind.DIRICHLET]
    assert [f.value for f in result.counts] == [(1, 1)]
    assert spaces(result) == {"u": FunctionSpace.H1}


class TestTypedFindings:
    """The findings carry typed fields next to their display interface."""

    def test_records_of_stokes(self):
        from qewton.equations.fixtures import (
            stokes,
        )  # pylint: disable=import-outside-toplevel

        problem = stokes()
        u, p = (next(s for s in problem.symbols() if s.name == n) for n in "up")
        result = AnalysisContext(problem.task(unknown=[u, p])).classification
        (block,) = result.blocks
        assert set(block.unknowns) == {u, p} and block.multiplier == p
        assert block.type is PdeType.SADDLE_POINT and block.subject == "p, u"
        assert {e.row.constraint_index for e in result.equations} == set(
            block.constraint_indices
        )
        assert {g.symbol: g.space for g in result.spaces} == result.space_of
        assert result.space_of[p] is FunctionSpace.L2

    def test_counts_per_unknown(self):

        x = Variable("x", dim=2)
        omega = Domain("Omega", ambient=x)
        wall = Boundary(omega)
        u, w = (FunctionSymbol(Variable(n, dim=1), x) for n in "uw")
        problem = Problem(
            (
                Eq(-lap(u, x), 0).on(omega),
                Eq(-lap(w, x), 0).on(omega),
                Eq(Restrict(u, wall), 0).on(wall),
                Eq(Restrict(u, wall), 1).on(wall),
            )
        )
        result = AnalysisContext(problem.task(unknown=[u, w])).classification
        (count,) = result.counts
        assert count.scope is CountScope.BOUNDARY and count.region == wall
        assert [(c.unknowns, c.given, c.needed) for c in count.per_unknown] == [
            ((u,), 2, 1),
            ((w,), 0, 1),
        ]
        assert count.value == (2, 2) and count.missing == 1
        assert result.missing_conditions == 1
        assert count.constraint_indices == (2, 3) and count.scope is CountScope.BOUNDARY
