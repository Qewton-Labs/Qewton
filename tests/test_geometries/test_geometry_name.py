"""A geometry's name and the geometry a sampler's points sample."""

from qewton.config.variables import Variable
from qewton.data.dataloaders.sampler.random_sampler import RandomUniformSampler
from qewton.geometries.continuous.domains_2d.rectangle import Rectangle
from qewton.geometries.discrete.sampled_geometry import SampledGeometry


def _rectangle():
    return Rectangle(Variable("x", 2), [0.0, 0.0], 1.0, 1.0)


def test_a_geometry_has_no_name_until_one_is_given():
    rectangle = _rectangle()
    assert rectangle.name is None
    rectangle.name = r"\Omega"
    assert rectangle.name == r"\Omega"
    rectangle.name = None
    assert rectangle.name is None


def test_a_boundary_starts_without_a_name():
    rectangle = _rectangle()
    rectangle.name = r"\Omega"
    assert rectangle.boundary.name is None


def test_sampled_points_know_the_geometry_they_sample():
    rectangle = _rectangle()
    assert SampledGeometry(rectangle, 10).discretization_of is rectangle


def test_a_samplers_points_know_their_geometry():
    rectangle = _rectangle()
    sampler = RandomUniformSampler(rectangle, 10)
    assert all(
        geometry.discretization_of is rectangle for geometry in sampler.sampled_geometries
    )
