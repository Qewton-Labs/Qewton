"""Sets made from geometries: names, the parts their markers name, and partitions."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, Gamma_D
import numpy as np
import pytest

from qewton.config.variables import Variable
from qewton.equations import (
    AnalysisContext,
    Boundary,
    Domain,
    Eq,
    FunctionSymbol,
    Interface,
    Part,
    Partition,
    Problem,
    Restrict,
    boundary_parts,
    div,
    domain,
    grad,
    subdomains,
    weak_form,
)
from qewton.equations.diagnostics import Severity
from qewton.equations.model import TaskError
from qewton.geometries.continuous.domains_2d.rectangle import Rectangle
from qewton.geometries.discrete.mesh import Mesh
from qewton.geometries.discrete.mesh_geometry import MeshGeometry

x = Variable("x", dim=2)
SIDES = {
    "bottom": (1, (0, 1)),
    "right": (2, (1, 2)),
    "top": (3, (2, 3)),
    "left": (4, (3, 0)),
}


def unit_square(sides=tuple(SIDES), name=None):
    """The unit square as two triangles, with the given sides and both cells marked."""
    labels = {side: (SIDES[side][0], 1) for side in sides}
    labels |= {"lower": (5, 2), "upper": (6, 2)}
    mesh = Mesh(
        vertices=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        cells=[[0, 1, 2], [0, 2, 3]],
        cell_markers=[5, 6],
        faces=[list(SIDES[side][1]) for side in sides],
        face_markers=[SIDES[side][0] for side in sides],
        marker_labels=labels,
    )
    return MeshGeometry(x, mesh, name=name)


def poisson(Omega, *boundary_conditions):
    u = FunctionSymbol(Variable("u", dim=1), x)
    f = FunctionSymbol(Variable("f", dim=1), x)
    equation = Eq(-div(grad(u, x), x), f).on(Omega)
    return Problem((equation, *(bc(u) for bc in boundary_conditions))), u


def dirichlet(part):
    return lambda u: Eq(Restrict(u, part), 0).on(part)


def messages(diagnostics, severity):
    return [d.message for d in diagnostics if d.severity is severity]


class TestParts:
    def test_boundary_parts_are_the_facet_markers(self):
        Omega = domain(unit_square(name="Omega"))
        parts = boundary_parts(Omega)
        assert [p.name for p in parts] == ["bottom", "right", "top", "left"]
        assert [p.marker_id for p in parts] == [1, 2, 3, 4]
        assert all(p.of == Boundary(Omega) for p in parts)

    def test_subdomains_are_the_cell_markers(self):
        Omega = domain(unit_square(name="Omega"))
        lower, upper = subdomains(Omega)
        assert (lower.name, lower.marker_id, upper.name, upper.marker_id) == (
            "lower",
            5,
            "upper",
            6,
        )
        assert lower.of == Omega
        assert Interface(lower, upper).codim == 1

    def test_parts_equal_the_ones_written_by_hand(self):
        Omega = domain(unit_square(name="Omega"))
        top = boundary_parts(Omega)[2]
        by_hand = Part("top", Boundary(Domain("Omega", ambient=x)))
        assert top == by_hand and hash(top) == hash(by_hand)
        assert Part("top", Boundary(Omega)).resolved_marker_id() == 3
        assert Part("inlet", Boundary(Omega)).resolved_marker_id() is None

    def test_geometries_without_markers_have_no_parts(self):
        square = domain(Rectangle(x, (0.0, 0.0), 1.0, 1.0, name="Omega"))
        with pytest.raises(ValueError, match="no boundary markers"):
            boundary_parts(square)
        with pytest.raises(ValueError, match="no geometry"):
            subdomains(Domain("Omega", ambient=x))


class TestGeometryMarkers:
    """What geometries answer about their markers."""

    def test_a_mesh_names_its_subdomains_and_boundary_parts(self):
        square = unit_square()
        assert [m.name for m in square.subdomain_markers()] == ["lower", "upper"]
        assert [m.id for m in square.boundary_markers()] == [1, 2, 3, 4]
        assert square.covers_cells({5, 6}) and not square.covers_cells({5})
        assert square.covers_boundary({1, 2, 3, 4})
        assert not square.covers_boundary({1, 2, 3})

    def test_a_continuous_geometry_has_no_markers(self):
        rectangle = Rectangle(x, origin=(0.0, 0.0), width=1.0, height=1.0)
        assert rectangle.subdomain_markers() == rectangle.boundary_markers() == ()
        assert not rectangle.covers_cells({1}) and not rectangle.covers_boundary({1})

    def test_a_domain_knows_whether_its_geometry_has_markers(self):
        assert domain(unit_square(name="Omega")).has_markers
        assert not Domain("Omega", ambient=x).has_markers


class TestPartitions:
    def test_a_problem_using_the_parts_knows_their_partition(self):
        Omega = domain(unit_square(name="Omega"))
        bottom, right, top, left = boundary_parts(Omega)
        problem, _ = poisson(Omega, dirichlet(bottom), dirichlet(top))
        (partition,) = problem.partitions
        assert partition == Partition(Boundary(Omega), (bottom, right, top, left))

    def test_without_its_parts_the_boundary_is_not_split(self):
        Omega = domain(unit_square(name="Omega"))
        problem, _ = poisson(Omega, dirichlet(Boundary(Omega)))
        assert not problem.partitions

    def test_a_declared_partition_comes_first(self):
        Omega = domain(unit_square(name="Omega"))
        bottom, *_ = boundary_parts(Omega)
        rest = Part("rest", Boundary(Omega))
        declared = Partition(Boundary(Omega), (bottom, rest))
        u = FunctionSymbol(Variable("u", dim=1), x)
        problem = Problem(
            (Eq(-div(grad(u, x), x), 0).on(Omega), dirichlet(bottom)(u)),
            partitions=(declared,),
        )
        assert problem.partitions == (declared,)

    def test_markers_that_do_not_cover_the_boundary_form_no_partition(self):
        Omega = domain(unit_square(("bottom", "right", "top"), name="Omega"))
        bottom, *_ = boundary_parts(Omega)
        problem, u = poisson(Omega, dirichlet(bottom))
        assert not problem.partitions
        found = messages(
            AnalysisContext(problem.task(unknown=[u])).diagnostics, Severity.WARNING
        )
        assert any("do not cover all of ∂Omega" in m for m in found)

    def test_a_part_that_is_no_marker_is_reported(self):
        Omega = domain(unit_square(name="Omega"))
        problem, u = poisson(Omega, dirichlet(Part("inlet", Boundary(Omega))))
        found = messages(
            AnalysisContext(problem.task(unknown=[u])).diagnostics, Severity.WARNING
        )
        assert any("inlet is no marker of the mesh of Omega" in m for m in found)

    def test_the_weak_form_uses_the_marked_parts(self):
        # u = 0 on the bottom, ∂ₙu = 0 written nowhere else: each other side keeps
        # its own boundary integral, on its own marker.
        Omega = domain(unit_square(name="Omega"))
        bottom, right, top, left = boundary_parts(Omega)
        problem, u = poisson(Omega, dirichlet(bottom))
        weak = weak_form(problem.task(unknown=[u]))
        text = str(weak.residuals[0])
        assert "ds(bottom)" not in text
        assert all(f"ds({p.name})" in text for p in (right, top, left))


class TestNames:
    def test_two_geometries_of_one_name_are_an_error(self):
        first, second = unit_square(), unit_square()  # both named "MeshGeometry"
        u = FunctionSymbol(Variable("u", dim=1), x)
        problem = Problem(
            (
                Eq(-div(grad(u, x), x), 0).on(domain(first)),
                Eq(Restrict(u, Boundary(domain(second))), 0).on(Boundary(domain(second))),
            )
        )
        found = messages(
            AnalysisContext(problem.task(unknown=[u])).diagnostics, Severity.ERROR
        )
        assert any("make a domain named 'MeshGeometry'" in m for m in found)

    def test_one_geometry_used_twice_is_fine(self):
        mesh = unit_square(name="Omega")
        problem, u = poisson(domain(mesh), dirichlet(Boundary(domain(mesh))))
        found = AnalysisContext(problem.task(unknown=[u])).diagnostics
        assert not messages(found, Severity.ERROR)


class TestTask:
    def test_a_domain_made_from_a_mesh_needs_no_mesh_in_the_task(self):
        Omega = domain(unit_square(name="Omega"))
        problem, u = poisson(Omega, dirichlet(Boundary(Omega)))
        f = next(s for s in problem.symbols() if s.variable.name == "f")
        task = problem.task(unknown=[u], fixed={f: np.ones((4, 1))})
        assert task.data[f].samples.shapes == {(4, 1)}

    def test_a_continuous_domain_still_needs_one(self):
        Omega = domain(Rectangle(x, (0.0, 0.0), 1.0, 1.0, name="Omega"))
        problem, u = poisson(Omega, dirichlet(Boundary(Omega)))
        f = next(s for s in problem.symbols() if s.variable.name == "f")
        with pytest.raises(TaskError, match="give a mesh"):
            problem.task(unknown=[u], fixed={f: np.ones((4, 1))})
