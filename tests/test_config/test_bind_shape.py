"""Binding the shape of data to a configuration (`DataConfiguration.bind_shape`)."""

import pytest

from qewton.config.axes import BatchAxes, EllipsisAxes, FeatureAxes, GeometryAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.errors import DataConfigMismatchError


def test_every_dim_takes_the_size_at_its_place():
    config = DataConfiguration(
        BatchAxes(None), GeometryAxes(shape=(None,)), FeatureAxes(shape=(3,))
    )
    config.bind_shape((5, 4, 3))
    assert config.shape == (5, 4, 3)


def test_an_ellipsis_is_bound_to_the_dims_it_stands_for():
    config = DataConfiguration(BatchAxes(None), EllipsisAxes(), FeatureAxes(shape=(3,)))
    config.bind_shape((5, 4, 7, 3))
    assert config.resolve().shape == (5, 4, 7, 3)


def test_several_ellipses_leave_open_where_the_dims_go():
    config = DataConfiguration(EllipsisAxes(), FeatureAxes(shape=(3,)), EllipsisAxes())
    with pytest.raises(DataConfigMismatchError, match="which ellipsis"):
        config.bind_shape((5, 3, 4))
    config.bind_shape((3,))
    assert config.resolve().shape == (3,)


def test_an_unknown_size_stays_open():
    config = DataConfiguration(BatchAxes(None), GeometryAxes(shape=(None,)))
    config.bind_shape((5, None))
    assert config.shape == (5, None)


@pytest.mark.parametrize("shape", [(5, 3), (5, 4, 4, 3)])
def test_the_number_of_dims_agrees(shape):
    config = DataConfiguration(
        BatchAxes(None), GeometryAxes(shape=(None,)), FeatureAxes(shape=(3,))
    )
    with pytest.raises(DataConfigMismatchError, match="does not fit"):
        config.bind_shape(shape)


def test_a_contradicting_size_names_its_origin():
    batch = BatchAxes(None)
    DataConfiguration(batch, FeatureAxes(shape=(1,))).bind_shape((5, 1), "the data of f")
    with pytest.raises(DataConfigMismatchError, match=r"5 \(from the data of f\).*6"):
        DataConfiguration(batch, FeatureAxes(shape=(1,))).bind_shape(
            (6, 1), "the data of u"
        )
