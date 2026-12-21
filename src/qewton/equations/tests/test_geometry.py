"""Tests for coordinates and sets."""

# pylint: disable=invalid-name  # module names mirror the plan's notation: Omega, Gamma_D
import pytest

from qewton.config.variables import Variable
from qewton.equations.geometry import (
    TimeVariable,
    check_coordinate,
    Boundary,
    Domain,
    Interface,
    Part,
    Partition,
    Product,
    Slice,
    domain,
    with_factors,
)
from qewton.geometries.base import PlaceholderGeometry
from qewton.geometries.continuous.domains_1d.interval import Interval as IntervalGeometry
from qewton.geometries.continuous.domains_2d.rectangle import Rectangle

x = Variable("x", dim=2)
t = TimeVariable()
Omega = Domain("Omega", ambient=x)
dO = Boundary(Omega)
Gamma_D = Part("Gamma_D", dO)
Gamma_N = Part("Gamma_N", dO)
Interval = Domain("I", ambient=t)
unit_square = Rectangle(x, origin=(0.0, 0.0), width=1.0, height=1.0)
unit_time = IntervalGeometry(t, 0.0, 1.0)


class TestCoordinates:
    def test_accepts_variable_with_positive_int_dim(self):
        assert check_coordinate(x) is x

    @pytest.mark.parametrize(
        "bad", [Variable("t"), Variable("z", dim=0), Variable("w", dim=(2, 2))]
    )
    def test_rejects_variables_that_are_not_coordinates(self, bad):
        with pytest.raises(ValueError):
            check_coordinate(bad)

    def test_rejects_non_variables(self):
        with pytest.raises(ValueError):
            check_coordinate("x")


class TestSetStructure:
    def test_domain_lives_in_its_ambient_coordinate(self):
        assert Omega.coordinates == frozenset({x})
        assert Omega.codim == 0

    def test_boundary_keeps_coordinates_and_adds_one_to_codim(self):
        assert dO.coordinates == frozenset({x})
        assert dO.codim == 1

    def test_part_takes_coordinates_and_codim_of_its_set(self):
        assert Gamma_D.coordinates == dO.coordinates
        assert Gamma_D.codim == 1

    def test_product_unions_coordinates_and_adds_codim(self):
        space_time = Product((Omega, Interval))
        assert space_time.coordinates == frozenset({x, t})
        assert space_time.codim == 0

    def test_slice_drops_one_dimension(self):
        initial = Product((Omega, Slice(t, 0.0)))
        assert initial.coordinates == frozenset({x, t})
        assert initial.codim == 1

    def test_product_rejects_shared_coordinates(self):
        with pytest.raises(ValueError):
            Product((Omega, Omega))

    def test_product_rejects_no_factors(self):
        with pytest.raises(ValueError):
            Product(())

    def test_slice_needs_a_scalar_coordinate(self):
        with pytest.raises(ValueError):
            Slice(x, 0.0)

    def test_domain_needs_a_coordinate(self):
        with pytest.raises(ValueError):
            Domain("bad", ambient=Variable("q"))


class TestEquality:
    def test_equal_structure_is_equal(self):
        assert Boundary(Domain("Omega", ambient=x)) == dO

    def test_coordinates_compare_by_name_and_dim(self):
        assert Domain("Omega", ambient=Variable("x", dim=2)) == Omega

    def test_sets_are_hashable(self):
        assert len({Omega, Domain("Omega", ambient=x), dO}) == 2


class TestIsSubset:
    def test_a_set_is_a_subset_of_itself(self):
        assert dO.is_subset_of(dO)

    def test_part_is_a_subset_of_the_boundary_it_belongs_to(self):
        assert Gamma_D.is_subset_of(dO)

    def test_nested_part_is_a_subset_of_the_outer_set(self):
        assert Part("inner", Gamma_D).is_subset_of(dO)

    def test_boundary_is_not_inside_the_open_domain(self):
        assert not dO.is_subset_of(Omega)
        assert not Gamma_D.is_subset_of(Omega)

    def test_different_parts_are_not_subsets_of_each_other(self):
        assert not Gamma_D.is_subset_of(Gamma_N)

    def test_slice_lies_in_its_coordinate_domain(self):
        assert Slice(t, 0.0).is_subset_of(Interval)
        assert not Slice(t, 0.0).is_subset_of(Omega)

    def test_product_is_a_subset_factorwise_in_any_order(self):
        assert Product((Interval, Omega)).is_subset_of(Product((Omega, Interval)))

    def test_initial_slice_is_a_subset_of_space_time(self):
        initial = Product((Omega, Slice(t, 0.0)))
        space_time = Product((Omega, Interval))
        assert initial.is_subset_of(space_time)
        assert not space_time.is_subset_of(initial)


class TestDomainGeometry:
    def test_coordinate_comes_from_the_geometry(self):
        with_geometry = Domain("Omega", geometry=unit_square)
        assert with_geometry.ambient == x
        assert with_geometry.coordinates == frozenset({x})

    def test_geometry_is_not_part_of_equality_or_hash(self):
        other = Rectangle(Variable("x", dim=2), origin=(0.0, 0.0), width=2.0, height=1.0)
        assert Domain("Omega", geometry=unit_square) == Domain("Omega", geometry=other)
        assert Domain("Omega", geometry=unit_square) == Omega
        assert hash(Domain("Omega", geometry=unit_square)) == hash(Omega)

    def test_ambient_must_match_the_geometry(self):
        with pytest.raises(ValueError):
            Domain("Omega", ambient=Variable("y", dim=2), geometry=unit_square)

    def test_domain_needs_an_ambient_or_a_geometry(self):
        with pytest.raises(ValueError):
            Domain("Omega")

    def test_a_product_geometry_is_refused(self):
        with pytest.raises(TypeError, match="product of domains"):
            Domain("Omega", geometry=unit_square * unit_time)


class TestDomainOfAGeometry:
    def test_the_domain_takes_the_name_of_the_geometry(self):
        square = Rectangle(x, origin=(0.0, 0.0), width=1.0, height=1.0)
        assert domain(square) == Domain("Rectangle", ambient=x)
        assert domain(square).geometry is square
        square.named("Omega")
        assert domain(square) == Omega

    def test_a_name_can_be_given(self):
        assert domain(unit_square, "Omega") == Omega
        named = Rectangle(x, origin=(0.0, 0.0), width=1.0, height=1.0, name="Omega")
        assert domain(named) == Omega

    def test_product_geometry_becomes_a_product_of_named_factors(self):
        square = Rectangle(x, origin=(0.0, 0.0), width=1.0, height=1.0, name="Omega")
        time = IntervalGeometry(t, 0.0, 1.0, name="I")
        space_time = domain(square * time)
        assert space_time == Product((Omega, Interval))
        assert space_time.coordinates == frozenset({x, t})

    def test_product_rejects_a_name(self):
        with pytest.raises(ValueError, match="no name of its own"):
            domain(unit_square * unit_time, "Omega")

    def test_only_geometries_are_accepted(self):
        with pytest.raises(TypeError):
            domain("Omega")  # type: ignore[arg-type]

    def test_any_geometry_with_a_coordinate_is_accepted(self):
        assert domain(PlaceholderGeometry(variable=x), "Omega") == Omega


class TestProductSyntax:
    def test_varargs_sequence_and_star_build_the_same_product(self):
        x, t = Variable("x", dim=2), TimeVariable()
        omega, interval = Domain("Omega", ambient=x), Domain("I", ambient=t)
        expected = Product((omega, interval))
        assert Product(omega, interval) == expected
        assert omega * interval == expected

    def test_products_are_flattened(self):
        x, y, t = (Variable(n, dim=1) for n in "xyt")
        a, b, c = (Domain(n, ambient=v) for n, v in (("A", x), ("B", y), ("C", t)))
        assert (a * b) * c == a * (b * c) == Product(a, b, c)
        assert len((a * b * c).factors) == 3

    def test_star_with_a_non_set_is_a_type_error(self):
        with pytest.raises(TypeError):
            Domain("A", ambient=Variable("x", dim=1)) * 2


class TestSetQueries:
    def test_each_set_knows_what_it_is_built_from(self):
        left, right = Part("L", Omega), Part("R", Omega)
        assert Omega.built_from() == ()
        assert dO.built_from() == (Omega,)
        assert Gamma_D.built_from() == (dO,)
        assert Product(Omega, Interval).built_from() == (Omega, Interval)
        assert Interface(left, right).built_from() == (left, right)

    def test_a_lifted_condition_knows_its_boundary_and_its_spatial_part(self):
        lifted = Product(Gamma_D, Interval)
        assert lifted.factors == (Gamma_D, Interval)
        assert Omega.factors == (Omega,)
        assert with_factors([lifted, Omega]) == (lifted, Gamma_D, Interval, Omega)
        assert lifted.containing_boundary == dO and Omega.containing_boundary is None
        assert lifted.spatial_factor(t) == Gamma_D
        assert lifted.factor_along(t) == Interval
        assert Gamma_D.on_boundary and not Part("S", Omega).on_boundary
        assert Part("S", Gamma_D).whole == dO and Omega.whole == Omega

    def test_a_slice_fixes_its_coordinate(self):
        initial = Product(Omega, Slice(t, 0.0))
        assert initial.sliced_coordinates == {t}
        assert initial.free_coordinates == {x}
        assert Gamma_D.sliced_coordinates == frozenset()
        assert initial.ordered_coordinates == (x, t)

    def test_a_set_moves_with_what_it_is_built_from_and_with_its_siblings(self):
        partitions = (Partition(dO, (Gamma_D, Gamma_N)),)
        assert Product(Gamma_D, Interval).depends_on(Omega)
        assert Gamma_N.depends_on(Gamma_D, partitions)
        assert not Gamma_N.depends_on(Gamma_D)
        assert not dO.depends_on(Gamma_D, partitions)

    def test_an_interface_moves_with_its_subdomains(self):
        left, right = Part("L", Omega), Part("R", Omega)
        assert Interface(left, right).depends_on(Omega)
        assert Interface(left, right).depends_on(right)
