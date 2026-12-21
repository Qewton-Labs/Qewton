"""Array data of scalar functions and the tasks learned from it, shared by the tests
of the measures. Values are given without the component axis of a scalar; it is
added here."""

from collections.abc import Mapping

from qewton.config.axes import BatchAxes, FeatureAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.problems.equations import ArrayData, Data, FunctionSymbol, Problem, Task


def with_component(values):
    """Values of a scalar with its component axis last: an array, or a list of
    arrays, one per sample."""
    if isinstance(values, list):
        return [value[..., None] for value in values]
    return values[..., None]


def stored(values, batch: BatchAxes, on=None) -> ArrayData:
    """Array data of a scalar along `batch`, its positions in the order of the
    function's inputs, at the points of `on` if given."""
    return ArrayData(with_component(values), batch=batch, on=on)


def configured(values, *axes) -> ArrayData:
    """Array data of a scalar stored along `axes`, then its component."""
    config = DataConfiguration(*axes, FeatureAxes(shape=(1,)))
    return ArrayData(with_component(values), config=config)


def learned(
    inputs: Mapping[FunctionSymbol, Data], outputs: Mapping[FunctionSymbol, Data]
) -> Task:
    """The task of finding the functions of `outputs` from their observations and
    from the data of `inputs`, without equations."""
    problem = Problem([], functions=[*inputs, *outputs])
    return problem.task(unknowns=list(outputs), given=inputs, observed=outputs)


def paired(inputs: Mapping[FunctionSymbol, object], outputs: Mapping) -> Task:
    """The task of learning the outputs from the inputs, scalars given by arrays of
    samples along one batch axes."""
    batch = BatchAxes(None)
    return learned(
        {f: stored(values, batch) for f, values in inputs.items()},
        {u: stored(values, batch) for u, values in outputs.items()},
    )
