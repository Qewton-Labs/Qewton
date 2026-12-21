"""Coverage, determination and the kind of a task."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, I, Gamma_D
from collections.abc import Iterator

import numpy as np
import pytest

from qewton.config.axes import BatchAxes
from qewton.config.variables import Variable
from qewton.problems.equations import (
    ArrayData,
    BatchKind,
    Boundary,
    ConstraintKind,
    Coord,
    CoverageAnalysis,
    DeterminationAnalysis,
    Determined,
    Direction,
    Domain,
    Eq,
    ExpressionData,
    FunctionSymbol,
    Gap,
    Interface,
    Part,
    Partition,
    Periodic,
    Problem,
    Requirement,
    Shift,
    Slice,
    TaskKindAnalysis,
    d,
    lap,
    sin,
)
from qewton.problems.equations.tests.test_analysis import (
    Gamma_D,
    I,
    T,
    Omega,
    Omega_1,
    Omega_2,
    drawn,
    f,
    heat,
    k,
    nu,
    one_way,
    p,
    report_of,
    t,
    u,
    x,
)

Gamma_N = Part("Gamma_N", Boundary(Omega))
Gamma_L, Gamma_R = Part("Gamma_L", Boundary(Omega)), Part("Gamma_R", Boundary(Omega))
diffusion = Eq(d(u, t) - lap(u, x), 0, on=Omega * I)
initial = Eq(u, 0, on=Omega * Slice(t, 0))
dirichlet = Eq(u, 0, on=Boundary(Omega) * I)


def gaps_of(problem: Problem, unknowns=(u,)) -> list[str]:
    """The gaps of a task of the problem, as the report lists them."""
    return str(report_of(problem, unknowns)[CoverageAnalysis]).splitlines()


@pytest.fixture(name="requirements")
def fixture_requirements():
    """The registry of requirements, restored after the test."""
    kept = dict(Requirement.registry)
    yield Requirement.registry
    Requirement.registry.clear()
    Requirement.registry.update(kept)


class TestCoverage:
    def test_a_condition_on_a_part_covers_an_undivided_boundary(self):
        assert report_of(heat)[CoverageAnalysis].complete

    def test_an_unknown_differentiated_twice_in_space_needs_a_boundary_constraint(self):
        assert gaps_of(Problem([diffusion, initial])) == [
            "u: no boundary constraint on ∂Omega"
        ]

    def test_a_first_order_unknown_needs_no_boundary_constraint(self):
        transport = Eq(d(u, t) + d(u, x[0]), 0, on=Omega * I)
        assert gaps_of(Problem([transport, initial])) == ["complete"]

    def test_a_divided_boundary_needs_a_constraint_on_every_part(self):
        partition = Partition(Boundary(Omega), (Gamma_D, Gamma_N))
        problem = Problem(
            [diffusion, initial, Eq(u, 0, on=Gamma_D * I)], partitions=[partition]
        )
        assert gaps_of(problem) == ["u: no boundary constraint on Gamma_N"]

    def test_the_sides_of_a_periodic_declaration_cover_each_other(self):
        problem = Problem(
            [diffusion, initial, Eq(Shift(u, x, (1.0, 0.0)), u, on=Gamma_L * I)],
            partitions=[Partition(Boundary(Omega), (Gamma_L, Gamma_R))],
            periodic=[Periodic(Gamma_L, Gamma_R, x, (1.0, 0.0))],
        )
        assert gaps_of(problem) == ["complete"]

    def test_a_condition_at_a_fixed_value_covers_a_one_dimensional_boundary(self):
        s = Variable("s", dim=1)
        line, w = Domain("L", ambient=s), FunctionSymbol(Variable("w", dim=1), s)
        problem = Problem([Eq(-lap(w, s), 1, on=line), Eq(w, 0, on=Slice(s, 0))])
        assert gaps_of(problem, unknowns=(w,)) == ["complete"]

    def test_the_time_order_counts_the_initial_constraints(self):
        wave = Eq(d(d(u, t), t) - lap(u, x), 0, on=Omega * I)
        coverage = report_of(Problem([wave, initial, dirichlet]))[CoverageAnalysis]
        assert coverage.of(u) == (Gap(u, ConstraintKind.INITIAL, None, 1, 2),)
        assert str(coverage) == "u: 1 of 2 initial constraints"

    def test_a_divided_domain_needs_an_equation_on_every_part(self):
        problem = Problem(
            [Eq(d(u, t) - lap(u, x), 0, on=Omega_1 * I), initial, dirichlet],
            partitions=[Partition(Omega, (Omega_1, Omega_2))],
        )
        assert gaps_of(problem) == ["u: no bulk constraint on Omega_2"]

    def test_a_declared_interface_needs_a_constraint(self):
        interface = Interface(Omega_1, Omega_2)
        bulk = [
            Eq(d(u, t) - lap(u, x), 0, on=Omega_1 * I),
            Eq(d(u, t) - 2 * lap(u, x), 0, on=Omega_2 * I),
            initial,
            dirichlet,
        ]
        declared = {
            "partitions": [Partition(Omega, (Omega_1, Omega_2))],
            "interfaces": [interface],
        }
        assert gaps_of(Problem(bulk, **declared)) == [
            f"u: no interface constraint on {interface}"
        ]
        joined = Problem([*bulk, Eq(u, 0, on=interface * I)], **declared)
        assert gaps_of(joined) == ["complete"]

    def test_a_new_requirement_is_a_new_class(self, requirements):
        class Global(Requirement):
            def gaps(self) -> Iterator[Gap]:
                for unknown in self.report.task.unknowns:
                    if not self.constraints(unknown, ConstraintKind.GLOBAL):
                        yield Gap(unknown, ConstraintKind.GLOBAL)

        assert requirements["Global"] is Global
        assert gaps_of(heat) == ["u: no global constraint"]


class TestDetermination:
    def test_an_open_coefficient_is_determined_by_observations(self):
        report = report_of(heat, unknowns=(u, nu), observed={u: 0.0})
        determination = report[DeterminationAnalysis]
        assert determination.determined == {
            u: Determined.EQUATIONS,
            nu: Determined.OBSERVATIONS,
        }
        assert str(determination) == "\n".join(
            [
                "u: by its equations; observed: u",
                "nu: by observations (open); observed: u",
            ]
        )

    def test_references_never_count(self):
        report = report_of(heat, unknowns=(u, nu), reference={u: 0.0, nu: 0.0})
        assert report[DeterminationAnalysis].determined[nu] is Determined.NOT

    def test_observations_close_a_gap(self):
        report = report_of(Problem([diffusion, dirichlet]), observed={u: 0.0})
        assert str(report[DeterminationAnalysis]) == (
            "u: by observations (no initial constraint); observed: u"
        )


class TestTaskKind:
    @pytest.mark.parametrize(
        "problem, unknowns, data, direction, reason",
        [
            (heat, (u,), {}, Direction.FORWARD, "the equations determine every unknown"),
            (
                heat,
                (u, nu),
                {"observed": {u: 0.0}},
                Direction.INVERSE,
                "nu is determined only with observations",
            ),
            (heat, (u, nu), {}, Direction.UNDERDETERMINED, "nu is not determined"),
            (
                Problem([], functions=[u]),
                (u,),
                {"observed": {u: 0.0}},
                Direction.DATA_DRIVEN,
                "no equation determines an unknown",
            ),
        ],
    )
    def test_the_direction_follows_the_determination(
        self, problem, unknowns, data, direction, reason
    ):
        kind = report_of(problem, unknowns, **data)[TaskKindAnalysis]
        assert (kind.direction, kind.direction_reason) == (direction, reason)

    def test_a_drawn_coefficient_makes_a_parameter_study(self):
        B = BatchAxes(None)
        problem = Problem([Eq(-k * lap(p, x), 1, on=Omega), Eq(p, 0, on=Boundary(Omega))])
        kind = report_of(problem, (p,), {k: drawn(k, B)})[TaskKindAnalysis]
        assert kind.batch_kind is BatchKind.PARAMETER_STUDY
        assert kind.batch_reason == "p varies with k"

    def test_a_varying_field_makes_operator_learning(self):
        B = BatchAxes(None)
        given = {k: drawn(k, B), f: ExpressionData(k * sin(Coord(x, 0)))}
        problem = Problem(one_way.constraints, functions=[k])
        kind = report_of(problem, (u, T), given)[TaskKindAnalysis]
        assert str(kind).splitlines()[1] == "operator learning: u varies with f(x, t)"

    def test_instances_of_observations_alone_are_a_single_problem(self):
        B = BatchAxes(None)
        observed = {u: ArrayData(np.zeros((5, 100, 1)), batch=B)}
        report = report_of(Problem([], functions=[u]), observed=observed)
        assert report[TaskKindAnalysis].batch_kind is BatchKind.SINGLE
