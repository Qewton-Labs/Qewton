"""The data features of tasks learned from data of every layout."""

# pylint: disable=missing-function-docstring
import numpy as np
import pytest

from qewton.config.axes import BatchAxes
from qewton.config.variables import TimeVariable, Variable
from qewton.geometries import GridGeometry
from qewton.problems.equations import ArrayData, FunctionSymbol, Problem, domain
from qewton.problems.equations.tests.catalog import I, Omega, poisson
from qewton.problems.fingerprint import DataFeature, Fingerprint

s, x = Variable("s", dim=1), Variable("x", dim=2)
t = TimeVariable()
J = domain(GridGeometry(t, np.linspace(0.0, 1.0, 10)[:, None] ** 2, name="J"))


class Lazy:
    """20 samples of 8 values, each made on access."""

    def __len__(self):
        return 20

    def __getitem__(self, index):
        return np.zeros((8, 1))


def learned(inputs, a_data, u_data, constant_a=False) -> Fingerprint:
    """The data features of learning u from a, both of `inputs`, or a constant."""
    a = FunctionSymbol(Variable("a", dim=1), None if constant_a else inputs)
    u = FunctionSymbol(Variable("u", dim=1), inputs)
    task = Problem([], functions=[a, u]).task(
        unknowns=[u], given={a: a_data}, observed={u: u_data}
    )
    return Fingerprint.of(task).group("data")


def pair(shape, **kwargs):
    """The same array data for a and u, on one batch axes."""
    batch = BatchAxes(None)
    return (
        ArrayData(np.zeros(shape), batch=batch, **kwargs),
        ArrayData(np.zeros(shape), batch=batch, **kwargs),
    )


@pytest.mark.parametrize(
    "inputs, shape, on, discretization, placed, spacing",
    [
        (s, (5, 16, 1), None, "grid", True, "unknown"),
        (x, (5, 8, 8, 1), None, "grid", True, "unknown"),
        (x, (5, 30, 1), None, "points", False, None),
        (x, (5, 4, 1), Omega, "mesh", True, None),
        (t, (5, 10, 1), I, "grid", True, "even"),
        (t, (5, 10, 1), J, "grid", True, "uneven"),
        (x * t, (5, 4, 10, 1), Omega * I, "mesh", True, "even"),
    ],
)
def test_where_the_values_sit(inputs, shape, on, discretization, placed, spacing):
    fingerprint = learned(inputs, *pair(shape, on=on))
    assert fingerprint[DataFeature.INPUTS_DISCRETIZATIONS] == (discretization,)
    assert fingerprint[DataFeature.OUTPUTS_DISCRETIZATIONS] == (discretization,)
    assert fingerprint[DataFeature.POINTS_PLACED] is placed
    assert fingerprint.get(DataFeature.GRIDS_SPACING) == spacing
    assert fingerprint[DataFeature.POINTS_MAX] == np.prod(shape[1:-1])
    assert fingerprint[DataFeature.SAMPLES] == 5


def test_one_value_per_sample_is_no_field():
    batch = BatchAxes(None)
    fingerprint = learned(
        x,
        ArrayData(np.zeros((5, 1)), batch=batch),
        ArrayData(np.zeros((5, 4, 1)), batch=batch, on=Omega),
        constant_a=True,
    )
    assert fingerprint[DataFeature.INPUTS_DISCRETIZATIONS] == ("one value per sample",)
    assert fingerprint[DataFeature.INPUTS_FIELD] is False
    assert fingerprint[DataFeature.OUTPUTS_FIELD] is True


def test_samples_of_different_sizes_have_no_fixed_points():
    samples = [np.zeros((10, 1)), np.zeros((12, 1))]
    fingerprint = learned(s, *pair_of_lists(samples))
    assert fingerprint[DataFeature.POINTS_FIXED] is False
    assert fingerprint[DataFeature.POINTS_MAX] == 12
    assert fingerprint.feature(DataFeature.POINTS_FIXED).why == (
        "a, u: points differ between samples"
    )


def pair_of_lists(samples):
    """The same list of samples for a and u, on one batch axes."""
    batch = BatchAxes(None)
    return ArrayData(list(samples), batch=batch), ArrayData(list(samples), batch=batch)


def test_samples_read_on_access():
    batch = BatchAxes(None)
    fingerprint = learned(
        s, ArrayData(Lazy(), batch=batch), ArrayData(np.zeros((20, 8, 1)), batch=batch)
    )
    assert fingerprint[DataFeature.IN_MEMORY] is False
    assert fingerprint[DataFeature.SHAPES_COMPLETE] is False
    assert fingerprint.feature(DataFeature.IN_MEMORY).why == "a: read on access"
    assert fingerprint[DataFeature.SAMPLES] == 20


def test_the_samples_are_the_instances_of_every_batch_axes():
    first, second = BatchAxes(None), BatchAxes(None)
    a = FunctionSymbol(Variable("a", dim=1), s)
    b = FunctionSymbol(Variable("b", dim=1), s)
    u = FunctionSymbol(Variable("u", dim=1), s)
    task = Problem([], functions=[a, b, u]).task(
        unknowns=[u],
        given={
            a: ArrayData(np.zeros((5, 8, 1)), batch=first),
            b: ArrayData(np.zeros((3, 8, 1)), batch=second),
        },
        observed={u: ArrayData(np.zeros((5, 3, 8, 1)), batch=(first, second))},
    )
    feature = Fingerprint.of(task).feature(DataFeature.SAMPLES)
    assert feature.value == 15 and feature.why == "5 × 3 instances"


def test_fixed_given_data_is_neither_input_nor_output():
    fingerprint = Fingerprint.of(poisson()).group("data")
    assert fingerprint[DataFeature.SAMPLES] == 1
    assert fingerprint[DataFeature.INPUTS_DISCRETIZATIONS] == ()
    assert DataFeature.POINTS_FIXED not in fingerprint


def test_a_task_without_array_data_has_no_data_features():
    a = FunctionSymbol(Variable("a", dim=1), None)
    u = FunctionSymbol(Variable("u", dim=1), x)
    task = Problem([], functions=[a, u]).task(unknowns=[u], given={a: 1.0})
    assert len(Fingerprint.of(task).group("data")) == 0
