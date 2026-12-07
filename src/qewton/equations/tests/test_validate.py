import pytest

from qewton.equations import (
    TimeVariable,
    Boundary,
    Domain,
    Eq,
    FunctionSymbol,
    Part,
    Partition,
    Periodic,
    Problem,
    Product,
    Restrict,
    Severity,
    Slice,
    Variable,
    d,
    dt,
    grad,
    lap,
    shift,
    validate,
)
from qewton.equations.diagnostics import Diagnostic, errors
from qewton.equations.fixtures import (
    delay,
    heat,
    neumann_poisson,
    periodic_poisson,
    poisson,
)

x = Variable("x", dim=2)
t = TimeVariable()
Omega = Domain("Omega", ambient=x)
dO = Boundary(Omega)
GD, GN = Part("Gamma_D", dO), Part("Gamma_N", dO)
u = FunctionSymbol(Variable("u", dim=1), x)
f = FunctionSymbol(Variable("f", dim=1), x)


def messages(problem, severity=None):
    return [
        d.message for d in validate(problem) if severity is None or d.severity is severity
    ]


def test_diagnostic_prints_severity_message_and_place():
    d = Diagnostic(Severity.WARNING, "careful", Omega)
    assert str(d) == "warning: careful  [Omega]"
    assert str(Diagnostic(Severity.ERROR, "bad")) == "error: bad"


class TestFixtures:
    @pytest.mark.parametrize(
        "make", [poisson, heat, neumann_poisson, delay, periodic_poisson]
    )
    def test_no_errors(self, make):
        assert errors(validate(make())) == ()

    def test_clean_problems_have_no_findings(self):
        assert validate(poisson()) == ()
        assert validate(periodic_poisson()) == ()
        assert validate(delay()) == ()

    def test_heat_only_warns_about_the_undeclared_unknown(self):
        assert [d.where.name for d in validate(heat())] == ["w"]


class TestPartitions:
    def problem(self, parts, whole=dO, held=(GD, GN)):
        return Problem(
            constraints=tuple(Eq(u, 0).on(part) for part in held),
            partitions=(Partition(whole, parts),),
        )

    def test_uncovered_part_is_warned(self):
        found = messages(self.problem((GD, GN), held=(GD,)), Severity.WARNING)
        assert found == ["No constraint holds on Gamma_N."]

    def test_a_condition_on_the_whole_boundary_covers_its_parts(self):
        assert messages(self.problem((GD, GN), held=(dO,)), Severity.WARNING) == []

    def test_an_equation_on_the_domain_covers_its_subdomains(self):
        left, right = Part("left", Omega), Part("right", Omega)
        problem = Problem(
            constraints=(Eq(-lap(u, x), f).on(Omega), Eq(u, 0).on(dO)),
            partitions=(Partition(Omega, (left, right)),),
        )
        assert messages(problem, Severity.WARNING) == []

    def test_an_equation_on_the_domain_does_not_cover_boundary_parts(self):
        found = messages(self.problem((GD, GN), held=(Omega,)), Severity.WARNING)
        assert found == [
            "No constraint holds on Gamma_D.",
            "No constraint holds on Gamma_N.",
        ]

    def test_a_condition_on_a_product_covers_the_parts_of_its_factors(self):
        I = Domain("I", ambient=t)
        w = FunctionSymbol(Variable("w", dim=1), x * t)
        problem = Problem(
            constraints=(
                Eq(dt(w, t) - lap(w, x), 0).on(Product((Omega, I))),
                Eq(w, 0).on(Product((dO, I))),
            ),
            partitions=(Partition(dO, (GD, GN)),),
        )
        assert not any(
            "No constraint holds" in m for m in messages(problem, Severity.WARNING)
        )

    def test_part_of_another_set(self):
        other = Part("Other", Boundary(Domain("Q", ambient=x)))
        found = messages(self.problem((GD, other)), Severity.ERROR)
        assert len(found) == 1 and "not of" in found[0]

    def test_duplicate_and_empty_parts(self):
        assert "listed twice" in messages(self.problem((GD, GD)), Severity.ERROR)[0]
        assert "at least one" in messages(self.problem(()), Severity.ERROR)[0]


class TestPeriodic:
    L = (2.0, 0)
    left, right = Part("L", dO), Part("R", dO)

    def problem(self, offset, declared=None):
        return Problem(
            constraints=(
                Eq(
                    Restrict(u, self.right),
                    shift(Restrict(u, self.left), x, offset),
                ).on(self.right),
            ),
            periodic=(Periodic(self.left, self.right, x, declared or self.L),),
        )

    def test_matching_offset_is_clean(self):
        assert errors(validate(self.problem(self.L))) == ()
        assert errors(validate(self.problem((-2, 0)))) == ()

    def test_wrong_offset_is_an_error(self):
        found = messages(self.problem((3.0, 0)), Severity.ERROR)
        assert len(found) == 1 and "declared periodic" in found[0]

    def test_declaration_without_a_constraint_is_warned(self):
        problem = Problem(
            constraints=(Eq(u, 0).on(self.right),),
            periodic=(Periodic(self.left, self.right, x, self.L),),
        )
        assert "relates the two" in messages(problem, Severity.WARNING)[0]


class TestDelays:
    I = Domain("I", ambient=t)
    H = Domain("H", ambient=t)
    w = FunctionSymbol(Variable("w", dim=1), t)
    phi = FunctionSymbol(Variable("phi", dim=1), t)

    def test_history_on_an_interval_is_enough(self):
        assert validate(delay()) == ()

    def test_missing_history(self):
        problem = Problem((Eq(dt(self.w, t), shift(self.w, t, -1)).on(self.I),))
        assert "needs history" in messages(problem, Severity.WARNING)[0]

    def test_a_slice_is_not_history(self):
        start = Slice(t, 0.0)
        problem = Problem(
            (
                Eq(dt(self.w, t), shift(self.w, t, -1)).on(self.I),
                Eq(Restrict(self.w, start), 1).on(start),
            ),
        )
        found = messages(problem, Severity.WARNING)
        assert any("not enough for a delay" in m for m in found)

    def test_advance_is_flagged(self):
        problem = Problem((Eq(dt(self.w, t), shift(self.w, t, 1)).on(self.I),))
        assert any("advance" in m for m in messages(problem))

    def test_symbolic_delay_counts_as_a_delay(self):
        tau = FunctionSymbol(Variable("tau", dim=1), None)
        problem = Problem((Eq(dt(self.w, t), shift(self.w, t, -tau)).on(self.I),))
        assert "needs history" in messages(problem, Severity.WARNING)[0]

    def test_no_check_without_a_time_variable(self):
        s = Variable("s", dim=1)
        w = FunctionSymbol(Variable("w", dim=1), s)
        problem = Problem((Eq(d(w, s), shift(w, s, -1)).on(Domain("S", ambient=s)),))
        assert validate(problem) == ()


class TestRestrictions:
    def test_restricting_to_a_subdomain_is_fine(self):
        # a restriction need not be lower-dimensional: the history of a delay is one
        assert validate(Problem((Eq(Restrict(u, Omega), 0).on(Omega),))) == ()

    def test_restricting_a_function_that_lacks_the_axis(self):
        c = FunctionSymbol(Variable("c", dim=1), None)
        problem = Problem((Eq(Restrict(c, dO), 0).on(dO),))
        assert "does not depend on x" in messages(problem, Severity.WARNING)[0]

    def test_a_boundary_trace_is_fine(self):
        assert validate(Problem((Eq(Restrict(u, dO), 0).on(dO),))) == ()

    def test_time_slice_is_fine(self):
        w = FunctionSymbol(Variable("w", dim=1), x * t)
        start = Product((Omega, Slice(t, 0.0)))
        problem = Problem((Eq(Restrict(w, start), 0).on(start),))
        assert validate(problem) == ()


class TestShapes:
    def test_conflicts_are_errors(self):
        a = FunctionSymbol(Variable("a"), x)
        b = FunctionSymbol(Variable("b", dim=1), x)
        c = FunctionSymbol(Variable("c", dim=2), x)
        problem = Problem((Eq(lap(a, x), b).on(Omega), Eq(grad(a, x), c).on(Omega)))
        assert errors(validate(problem)) == ()
        bad = Problem((Eq(lap(a, x), b).on(Omega), Eq(a, c).on(Omega)))
        assert len(errors(validate(bad))) == 1

    def test_errors_come_first(self):
        a = FunctionSymbol(Variable("a"), x)
        b = FunctionSymbol(Variable("b"), x)
        c = FunctionSymbol(Variable("c", dim=2), x)
        d = FunctionSymbol(Variable("d", dim=1), x)
        problem = Problem((Eq(b, 0).on(Omega), Eq(a, c).on(Omega), Eq(a, d).on(Omega)))
        found = validate(problem)
        assert found[0].severity is Severity.ERROR


class TestSlices:
    omega = Domain("Omega", ambient=Variable("x", dim=2))
    x = omega.ambient
    u = FunctionSymbol(Variable("u", dim=1), x * t)

    def test_a_time_slice_of_a_time_dependent_function_is_fine(self):
        start = Product((self.omega, Slice(t, 0.0)))
        problem = Problem((Eq(Restrict(self.u, start), 0).on(start),))
        assert not any("slice" in m for m in messages(problem))

    def test_a_slice_of_a_coordinate_no_function_has_is_flagged(self):
        s = Variable("s", dim=1)
        start = Product((self.omega, Slice(s, 0.0)))
        problem = Problem((Eq(self.u, 0).on(start),))
        found = messages(problem, Severity.WARNING)
        assert any("slice of s" in m and "no function" in m for m in found)


@pytest.mark.parametrize("time", [Variable("t", dim=1), TimeVariable()])
def test_a_derivative_along_a_plain_variable_is_warned(time):
    x = Variable("x", dim=2)
    u = FunctionSymbol(Variable("u", dim=1), x * time)
    on = Domain("Omega", ambient=x) * Domain("I", ambient=time)
    eq = Eq(d(u, time) - lap(u, x), 0).on(on)
    messages = [d.message for d in validate(Problem((eq,)))]
    warned = any("no time variable" in m and "TimeVariable" in m for m in messages)
    assert warned is not isinstance(time, TimeVariable)
