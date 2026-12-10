"""Coordinates, sets, declarations and sets made from geometries."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, Gamma_D
import pytest

from qewton.config.variables import Variable
from qewton.geometries.continuous.domains_1d.interval import Interval as IntervalGeometry
from qewton.geometries.continuous.domains_2d.rectangle import Rectangle
from qewton.new_equations import (
    Boundary,
    Domain,
    Interface,
    Part,
    Partition,
    Periodic,
    Product,
    Slice,
    TimeVariable,
    boundary_parts,
    check_coordinate,
    check_coordinate_product,
    coordinate_value,
    coordinate_factors,
    domain,
    subdomains,
    value_shape,
    with_factors,
)
from qewton.new_equations.tests.meshes import unit_square

x = Variable("x", dim=2)
y = Variable("y", dim=1)
t = TimeVariable()
Omega = Domain("Omega", ambient=x)
I = Domain("I", ambient=t)
dOmega = Boundary(Omega)
Gamma_D = Part("Gamma_D", dOmega)
Gamma_N = Part("Gamma_N", dOmega)
Omega_1 = Part("Omega_1", Omega)
Omega_2 = Part("Omega_2", Omega)
start = Slice(t, 0)


class TestCoordinates:
    def test_a_coordinate_has_a_positive_integer_dim(self):
        assert check_coordinate(x) is x

    @pytest.mark.parametrize(
        "bad", [Variable("z"), Variable("z", dim=0), Variable("z", dim=(2, 2)), "x"]
    )
    def test_anything_else_is_refused(self, bad):
        with pytest.raises(ValueError):
            check_coordinate(bad)

    def test_a_product_of_coordinates_splits_into_its_factors(self):
        assert check_coordinate_product(x * t)
        assert coordinate_factors(x * t) == (x, t)
        assert coordinate_factors(x) == (x,)

    def test_a_component_stands_for_its_coordinate(self):
        assert coordinate_factors(x[0]) == (x,)

    def test_value_shapes(self):
        assert value_shape(1) == ()
        assert value_shape(3) == (3,)
        assert value_shape((2, 2)) == (2, 2)

    def test_a_coordinate_value_has_one_number_per_dimension(self):
        assert coordinate_value(t, 1) == 1.0
        assert coordinate_value(x, [1, 0]) == (1.0, 0.0)
        with pytest.raises(ValueError, match="needs 2 numbers"):
            coordinate_value(x, 1.0)
        with pytest.raises(ValueError, match="needs a number"):
            coordinate_value(t, (1.0,))
        with pytest.raises(TypeError):
            coordinate_value(t, True)

    def test_time_is_a_one_dimensional_variable_named_t(self):
        assert t.name == "t" and t.dim == 1


class TestStructure:
    def test_coordinates_and_codim(self):
        assert (Omega.coordinates, Omega.codim) == ((x,), 0)
        assert (dOmega.coordinates, dOmega.codim) == ((x,), 1)
        assert (Gamma_D.coordinates, Gamma_D.codim) == ((x,), 1)
        assert (start.coordinates, start.codim) == ((t,), 1)

    def test_a_product_is_flat_and_ordered_by_factors(self):
        product = (Omega * I) * Domain("Y", ambient=y)
        assert product == Product(Omega, I, Domain("Y", ambient=y))
        assert product.coordinates == (x, t, y)
        assert Omega.factors == (Omega,)

    def test_factors_of_a_product_must_not_share_coordinates(self):
        with pytest.raises(ValueError, match="share coordinates x"):
            Product(Omega, Omega_1)

    def test_a_slice_fixes_its_coordinate(self):
        initial = Omega * start
        assert initial.sliced_coordinates == {t}
        assert initial.free_coordinates == {x}
        assert initial.codim == 1

    def test_whole_boundary_and_normal(self):
        assert Gamma_D.whole == dOmega
        assert Gamma_D.on_boundary and Gamma_D.has_normal
        assert not Omega_1.on_boundary and not Omega_1.has_normal
        assert (Gamma_D * I).on_boundary
        assert (Omega * I).factor_along(t) == I

    def test_subsets(self):
        assert Omega_1.is_subset_of(Omega)
        assert Gamma_D.is_subset_of(dOmega)
        assert not dOmega.is_subset_of(Omega)
        assert start.is_subset_of(I)
        assert (Omega_1 * start).is_subset_of(Omega * I)
        assert not (Omega * I).is_subset_of(Omega_1 * I)

    def test_text(self):
        assert str(Boundary(Omega * I)) == "∂(Omega × I)"
        assert str(Gamma_D * I) == "Gamma_D × I"
        assert str(Omega * start) == "Omega × {t = 0}"
        assert str(Interface(Omega_1, Omega_2)) == "Omega_1 | Omega_2"


class TestValidation:
    def test_a_domain_needs_a_coordinate(self):
        with pytest.raises(ValueError):
            Domain("Omega")

    def test_a_slice_needs_a_one_dimensional_coordinate_and_a_number(self):
        with pytest.raises(ValueError):
            Slice(x, 0)
        with pytest.raises(TypeError):
            Slice(t, "0")

    def test_an_interface_lies_between_two_subdomains_of_one_set(self):
        with pytest.raises(ValueError):
            Interface(Omega_1, Omega_1)
        with pytest.raises(ValueError):
            Interface(Gamma_D, Gamma_N)
        with pytest.raises(TypeError):
            Interface(Omega, Omega_1)  # type: ignore[arg-type]


class TestDeclarations:
    def test_a_partition_is_made_of_parts_of_its_whole(self):
        assert str(Partition(dOmega, (Gamma_D, Gamma_N))) == "∂Omega = Gamma_D ⊔ Gamma_N"
        with pytest.raises(ValueError):
            Partition(Omega, (Gamma_D,))
        with pytest.raises(ValueError):
            Partition(dOmega, (Gamma_D, Gamma_D))
        with pytest.raises(ValueError):
            Partition(dOmega, ())

    def test_periodic_offset_matches_its_axis(self):
        periodic = Periodic(Gamma_D, Gamma_N, x, (1, 0))
        assert periodic.offset == (1, 0)
        assert periodic.matches((-1, 0)) and not periodic.matches((0, 1))
        with pytest.raises(ValueError):
            Periodic(Gamma_D, Gamma_N, x, 1.0)
        with pytest.raises(ValueError):
            Periodic(Gamma_D, Gamma_N, x, (0, 0))
        with pytest.raises(ValueError):
            Periodic(Gamma_D, Gamma_D, x, (1, 0))
        with pytest.raises(TypeError):
            Periodic(Gamma_D, Gamma_N, x, ("a", 0))


class TestFromGeometries:
    def test_a_domain_takes_coordinate_and_name_of_its_geometry(self):
        square = Rectangle(x, origin=(0.0, 0.0), width=1.0, height=1.0, name="Omega")
        made = domain(square)
        assert made == Omega
        assert made.geometry is square
        assert domain(square, "Square").name == "Square"

    def test_a_product_geometry_gives_the_product_of_domains(self):
        square = Rectangle(x, origin=(0.0, 0.0), width=1.0, height=1.0, name="Omega")
        interval = IntervalGeometry(t, 0.0, 1.0, name="I")
        assert domain(square * interval) == Omega * I
        with pytest.raises(ValueError):
            domain(square * interval, "Q")

    def test_markers_name_boundary_parts_and_subdomains(self):
        meshed = domain(unit_square(x, name="Omega"))
        parts = boundary_parts(meshed)
        assert [p.name for p in parts] == ["bottom", "right", "top", "left"]
        assert [p.marker_id for p in parts] == [1, 2, 3, 4]
        assert [p.name for p in subdomains(meshed)] == ["lower", "upper"]
        assert meshed.discrete_geometry is meshed.geometry

    def test_a_part_written_by_hand_binds_to_the_marker_of_its_name(self):
        meshed = domain(unit_square(x, name="Omega"))
        assert Part("top", Boundary(meshed)).resolved_marker_id == 3
        assert Part("nowhere", Boundary(meshed)).resolved_marker_id is None

    def test_markers_that_cover_a_whole_partition_it(self):
        meshed = domain(unit_square(x, name="Omega"))
        bottom = boundary_parts(meshed)[0]
        partitions = Partition.of_markers([bottom * I])
        assert len(partitions) == 1
        partition = partitions[0]
        assert partition.whole == Boundary(meshed) and len(partition.parts) == 4
        partly = domain(unit_square(x, sides=("bottom", "top"), name="Omega"))
        assert not Partition.of_markers(boundary_parts(partly))

    def test_a_domain_without_markers_has_no_parts(self):
        with pytest.raises(ValueError, match="no boundary markers"):
            boundary_parts(Omega)
        with pytest.raises(ValueError, match="no subdomain markers"):
            subdomains(Omega)

    def test_with_factors(self):
        assert with_factors([Omega * I, Omega]) == (Omega * I, Omega, I)
