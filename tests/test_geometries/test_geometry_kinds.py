"""Every geometry is of a concrete kind: the bases are abstract, an unknown
geometry is a placeholder, given points are a point cloud."""

import inspect

import numpy as np
import pytest

from qewton.config.variables import Variable
from qewton.geometries import DiscreteGeometry, Geometry, PlaceholderGeometry
from qewton.geometries.continuous.base import ContinuousGeometry
from qewton.geometries.continuous.domains_2d.rectangle import Rectangle
from qewton.geometries.discrete.point_cloud import PointCloud


@pytest.mark.parametrize("base", [Geometry, ContinuousGeometry, DiscreteGeometry])
def test_the_bases_are_abstract(base):
    assert inspect.isabstract(base)


def test_a_placeholder_has_a_shape_but_no_extent():
    placeholder = PlaceholderGeometry(shape=(4, 5))
    assert placeholder.shape == (4, 5)
    with pytest.raises(ValueError):
        placeholder.bounding_box()


def test_given_points_of_a_geometry_are_a_point_cloud():
    rectangle = Rectangle(Variable("x", 2), [0.0, 0.0], 1.0, 1.0)
    points = rectangle.discretize(np.random.rand(10, 2))
    assert isinstance(points, PointCloud)
    assert points.discretization_of is rectangle
