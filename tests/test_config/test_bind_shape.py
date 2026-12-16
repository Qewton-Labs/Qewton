"""Binding the shape of data to a configuration
(`DynamicDataConfiguration.bind_shape`)."""

import pytest

from qewton.config.axes import BatchAxes, EllipsisAxes, FeatureAxes, GeometryAxes
from qewton.config.data_configurations import DynamicDataConfiguration
from qewton.config.errors import DataConfigMismatchError
from qewton.config.matching import Matching


def _bindable(*axes, matching=None):
    return DynamicDataConfiguration(*axes, matching=matching or Matching())


def test_every_dim_takes_the_size_at_its_place():
    config = _bindable(BatchAxes(None), GeometryAxes(shape=(None,)), FeatureAxes(shape=(3,)))
    config.bind_shape((5, 4, 3))
    assert config.resolve().shape == (5, 4, 3)


def test_an_ellipsis_is_bound_to_the_dims_it_stands_for():
    config = _bindable(BatchAxes(None), EllipsisAxes(), FeatureAxes(shape=(3,)))
    config.bind_shape((5, 4, 7, 3))
    assert config.resolve().shape == (5, 4, 7, 3)


def test_several_ellipses_leave_open_where_the_dims_go():
    config = _bindable(EllipsisAxes(), FeatureAxes(shape=(3,)), EllipsisAxes())
    with pytest.raises(DataConfigMismatchError, match="which ellipsis"):
        config.bind_shape((5, 3, 4))
    config.bind_shape((3,))
    assert config.resolve().shape == (3,)


def test_an_unknown_size_stays_open():
    config = _bindable(BatchAxes(None), GeometryAxes(shape=(None,)))
    config.bind_shape((5, None))
    assert config.resolve().shape == (5, None)


@pytest.mark.parametrize("shape", [(5, 3), (5, 4, 4, 3)])
def test_the_number_of_dims_agrees(shape):
    config = _bindable(BatchAxes(None), GeometryAxes(shape=(None,)), FeatureAxes(shape=(3,)))
    with pytest.raises(DataConfigMismatchError, match="does not fit"):
        config.bind_shape(shape)


def test_a_contradicting_size_names_its_origin():
    matching, batch = Matching(), BatchAxes(None)
    _bindable(batch, FeatureAxes(shape=(1,)), matching=matching).bind_shape(
        (5, 1), "the data of f"
    )
    with pytest.raises(DataConfigMismatchError, match=r"5 \(from the data of f\).*6"):
        _bindable(batch, FeatureAxes(shape=(1,)), matching=matching).bind_shape(
            (6, 1), "the data of u"
        )


def test_the_declared_axes_stay_unchanged():
    batch = BatchAxes(None)
    _bindable(batch, FeatureAxes(shape=(1,))).bind_shape((5, 1))
    _bindable(batch, FeatureAxes(shape=(1,))).bind_shape((6, 1))
    assert batch.shape[0].size is None
