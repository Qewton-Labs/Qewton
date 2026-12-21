"""Constraints and problems."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, Gamma_D
import pytest

from qewton.config.variables import TimeVariable, Variable
from qewton.problems.equations import (
    AxisError,
    Boundary,
    Complementary,
    Const,
    Constraint,
    Domain,
    Eq,
    FunctionSymbol,
    Ge,
    Integral,
    Interface,
    Le,
    Normal,
    Part,
    Partition,
    Periodic,
    Problem,
    Relation,
    ShapeError,
    Slice,
    boundary_parts,
    d,
    domain,
    dot,
    grad,
    lap,
)
from qewton.problems.equations.tests.meshes import unit_square

x = Variable("x", dim=2)
t = TimeVariable()
Omega = Domain("Omega", ambient=x)
I = Domain("I", ambient=t)
dOmega = Boundary(Omega)
Gamma_D, Gamma_N = Part("Gamma_D", dOmega), Part("Gamma_N", dOmega)

u = FunctionSymbol(Variable("u", dim=1), x * t)
v = FunctionSymbol(Variable("v", dim=2), x)
f = FunctionSymbol(Variable("f", dim=1), x)
u0 = FunctionSymbol(Variable("u0", dim=1), x)
p = FunctionSymbol(Variable("p", dim=1), x)

heat_equation = Eq(d(u, t) - lap(u, x), f, on=Omega * I, name="heat")


class TestConstraint:
    def test_a_relation_builds_its_constraint(self):
        built = Le(u, 1, on=Omega * I)
        assert built == Constraint(u, Le, Const(1), Omega * I)
        assert all(isinstance(r, Relation) for r in (Eq, Le, Ge, Complementary))

    def test_the_set_is_given_directly_or_later(self):
        assert Eq(u, 0).on(Gamma_D * I) == Eq(u, 0, on=Gamma_D * I)
        assert Eq(u, 0).on(Gamma_D * I, name="wall").name == "wall"

    def test_a_set_is_given_once(self):
        with pytest.raises(ValueError, match="holds on a set already"):
            Eq(u, 0, on=Gamma_D * I).on(Gamma_N * I)

    def test_the_sides_have_one_shape_where_a_number_fits_any(self):
        assert Eq(v, 0, on=Omega).relation is Eq
        with pytest.raises(ShapeError, match=r"shapes \(2,\) and \(\)"):
            Eq(v, f, on=Omega)

    def test_the_sides_vary_only_with_the_coordinates_of_the_set(self):
        with pytest.raises(AxisError, match="Gamma_D × I for time"):
            Eq(u, 0, on=Gamma_D)

    def test_on_a_slice_the_sides_are_evaluated_at_it(self):
        initial = Eq(u, u0, on=Omega * Slice(t, 0))
        assert initial.free_coordinates == {x, t}

    def test_the_sides_are_expressions(self):
        with pytest.raises(TypeError):
            Constraint("u", Eq, Const(0))
        with pytest.raises(TypeError):
            Constraint(u, "=", Const(0))

    def test_functions_in_order_of_first_appearance(self):
        assert heat_equation.symbols() == (u, f)

    @pytest.mark.parametrize(
        "constraint, text",
        [
            (heat_equation, "heat: ∂_t u - Δ_x u = f on Omega × I"),
            (Ge(u, 0, on=Omega * I), "u ≥ 0 on Omega × I"),
            (Complementary(u, f, on=Omega * I), "u ⊥ f on Omega × I"),
            (Eq(Integral(p, Omega), 0), "∫_{Omega} p = 0 globally"),
        ],
    )
    def test_text(self, constraint, text):
        assert str(constraint) == text


class TestProblem:
    def test_entries_are_of_their_kind(self):
        with pytest.raises(TypeError, match="Eq"):
            Problem([lap(u, x)])
        with pytest.raises(TypeError, match="Partition"):
            Problem([heat_equation], partitions=[Omega])

    def test_a_problem_needs_a_constraint_or_a_function(self):
        with pytest.raises(ValueError, match="needs a constraint or a function"):
            Problem([])
        assert Problem([], functions=[u]).symbols() == (u,)

    def test_a_constraint_without_set_holds_globally(self):
        assert Problem([Eq(Integral(p, Omega), 0)]).constraints[0].holds_on is None
        with pytest.raises(AxisError, match="holds globally"):
            Problem([Eq(p, 0)])

    def test_the_time_coordinate(self):
        assert Problem([heat_equation]).time is t
        assert Problem([Eq(-lap(f, x), 1, on=Omega)]).time is None

    def test_one_time_coordinate(self):
        s = TimeVariable("s")
        w = FunctionSymbol(Variable("w", dim=1), x * s)
        with pytest.raises(ValueError, match="one time coordinate"):
            Problem([heat_equation, Eq(w, 0, on=Omega * Domain("S", ambient=s))])

    def test_time_is_not_also_a_plain_variable(self):
        plain = Variable("t", dim=1)
        w = FunctionSymbol(Variable("w", dim=1), x * plain)
        with pytest.raises(ValueError, match="TimeVariable and as a plain"):
            Problem([heat_equation, Eq(w, 0, on=Omega * Domain("J", ambient=plain))])

    def test_symbols_sets_and_coordinates(self):
        problem = Problem(
            [heat_equation, Eq(u, 0, on=Gamma_D * I)],
            partitions=[Partition(dOmega, (Gamma_D, Gamma_N))],
            functions=[p],
        )
        assert problem.symbols() == (u, f, p)
        assert problem.sets() == (Omega * I, Gamma_D * I, dOmega, Gamma_D, Gamma_N)
        assert problem.coordinates() == {x, t}

    def test_mesh_markers_add_partitions(self):
        meshed = domain(unit_square(x, name="Omega"))
        bottom = boundary_parts(meshed)[0]
        problem = Problem([Eq(u, 0, on=bottom * I)])
        partition = problem.partition_of(Boundary(meshed))
        assert partition is not None and len(partition.parts) == 4

    def test_a_declared_partition_comes_first(self):
        meshed = domain(unit_square(x, name="Omega"))
        bottom, *rest = boundary_parts(meshed)
        others = Part("others", Boundary(meshed))
        declared = Partition(Boundary(meshed), (bottom, others))
        problem = Problem([Eq(u, 0, on=bottom * I)], partitions=[declared])
        assert problem.partitions == (declared,)
        assert len(rest) == 3

    def test_text(self):
        left, right = Part("left", Omega), Part("right", Omega)
        problem = Problem(
            [heat_equation, Eq(dot(grad(u, x), Normal(Gamma_N)), 0, on=Gamma_N * I)],
            partitions=[Partition(dOmega, (Gamma_D, Gamma_N))],
            interfaces=[Interface(left, right)],
            periodic=[Periodic(Gamma_D, Gamma_N, x, (1, 0))],
            functions=[p],
        )
        assert str(problem).splitlines() == [
            "1. heat: ∂_t u - Δ_x u = f on Omega × I",
            "2. dot(∇_x u, n_{Gamma_N}) = 0 on Gamma_N × I",
            "functions without constraints: p",
            "partitions: ∂Omega = Gamma_D ⊔ Gamma_N",
            "periodic: Gamma_N = Gamma_D + (1, 0) along x",
            "interfaces: left | right",
            "time: t",
        ]
