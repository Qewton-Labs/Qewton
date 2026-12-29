"""Test matrix of the splits of a run placed over several ranks: graph × mode.

The sample dims of the sources are divided across the ranks; at every node
the position the divided dim lands in among its declared axes decides
whether it runs on its part, combines across the ranks (a reduction that
declares its `Combination`) or needs the whole dim (planning raises), see
:class:`~qewton.graphs.splits.Splits`. EXPECTED gives, per graph and mode,
the combining reductions by class name, or the message planning raises
with.
"""

from typing import Annotated, Any, Callable

import numpy as np
import pytest

import qewton
from qewton.algorithms.building_blocks.conv import BatchNorm
from qewton.algorithms.building_blocks.math import Mean, Std, Sum
from qewton.backends import backend_named, use_backend
from qewton.config.axes import AxesDim, FeatureAxes, GeometryAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.constraints import PINNConstraint
from qewton.geometries import Rectangle
from qewton.graphs.graphs import Graph
from qewton.graphs.nodes import Node
from qewton.graphs.splits import Splits
from qewton.optim.base import EvaluationPhase

TORCH = backend_named("torch")
X, U = qewton.Variable("x", 2), qewton.Variable("u", 1)
RNG = np.random.default_rng(0)


def _tensor(*shape):
    return TORCH.build_tensor(RNG.normal(size=shape).astype(np.float32), qewton.Float32, qewton.cpu)


def _loader(n, *arrays):
    """A loader of `n` samples; per array its axes after the batch and their sizes."""
    configs = [qewton.DataConfiguration(qewton.BatchAxes(n), *axes) for axes, _ in arrays]
    values = [_tensor(n, *sizes) for _, sizes in arrays]
    return qewton.DataLoader(qewton.ArrayLikeDataSet(values, configs), batch_size=n // 2)


def _supervised(model, channels_and_grid=None):
    if channels_and_grid is None:
        data = _loader(16, ([FeatureAxes(X)], [2]), ([FeatureAxes(U)], [1]))
    else:
        c, g = channels_and_grid
        axes = lambda: [FeatureAxes(shape=(c,)), GeometryAxes(shape=(g, g))]  # noqa: E731
        data = _loader(8, (axes(), [c, g, g]), (axes(), [c, g, g]))
    graph, constraint = Graph(), qewton.MSEConstraint()
    graph.connect(data.output_ports[0], model.input_ports[0])
    graph.connect(model.output_ports[0], constraint.input_1)
    graph.connect(data.output_ports[1], constraint.input_2)
    return graph


def _pinn(reduction=None):
    model = qewton.FCN(in_neurons=X, hidden_neurons=8, out_neurons=U, n_hidden_layers=1)

    def residual(u: U, x: X):  # type: ignore[valid-type]
        return u.laplacian(x) + 1.0

    pipeline = qewton.PINNPipeline(
        qewton.RandomUniformSampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), n_points=16), [model], residual=residual
    )
    if reduction is None:
        return pipeline
    sampler = qewton.RandomUniformSampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), n_points=16)
    constraint = PINNConstraint(qewton.FromFunctionNode(lambda x: model(x), name="residual"), reduction=reduction)
    graph = Graph()
    graph.connect(sampler.get_output_port(X), constraint.input_ports[0])
    return graph


POINTS = GeometryAxes(shape=(AxesDim(),))


class CenteredPoints(Node):
    """Points minus their mean: mixes the points along its geometry axes."""

    def forward(
        self, x: Annotated[Any, DataConfiguration(POINTS, FeatureAxes(X))]
    ) -> Annotated[Any, DataConfiguration(POINTS, FeatureAxes(X))]:
        return x - self.backend.math.mean(x, axis=0, keepdims=True)


def _centered_points():
    sampler = qewton.RandomUniformSampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), n_points=16)
    graph, centered, mean = Graph(), CenteredPoints(name="centered"), Mean()
    graph.connect(sampler.get_output_port(X), centered.input_ports[0])
    graph.connect(centered.output_ports[0], mean.input_ports[0])
    return graph


def _batch_norm(fixed=False):
    norm = BatchNorm(num_features=2, dim=2)
    if fixed:
        norm.setup()
        norm.fix_node_state()
    return _supervised(norm, (2, 4))


#: name: the graph.
GRAPHS: dict[str, Callable[[], Graph]] = {
    "fcn-data": lambda: _supervised(qewton.FCN(in_neurons=X, hidden_neurons=8, out_neurons=U, n_hidden_layers=1)),
    "cnn-data": lambda: _supervised(
        qewton.CNN(in_channels=2, hidden_channels=4, out_channels=2, n_hidden_layers=1, kernel_size=(3, 3)), (2, 4)
    ),
    "fno-data": lambda: _supervised(
        qewton.FNO(n_modes=(2, 2), in_channels=2, out_channels=2, hidden_channels=4, n_layers=1,
                   positional_embedding=None), (2, 4)
    ),
    "pinn": _pinn,
    "pinn-sum": lambda: _pinn(Sum()),
    "pinn-std": lambda: _pinn(Std()),
    "points-mixed": _centered_points,
    "batch-norm": _batch_norm,
    "batch-norm-fixed": lambda: _batch_norm(fixed=True),
}

MODES = (EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION)

#: (name, mode or None for every mode): the combining reductions by class
#: name, or the message planning raises with.
EXPECTED: dict[tuple, Any] = {
    ("fcn-data", None): ["Mean"],
    ("cnn-data", None): ["Mean"],
    ("fno-data", None): ["Mean"],
    ("pinn", None): ["Mean"],
    ("pinn-sum", None): ["Sum"],
    ("pinn-std", None): "does not combine",
    ("points-mixed", None): "mixes the elements along its GeometryAxes",
    ("batch-norm", EvaluationPhase.TRAIN): "mixes the samples of its batch",
    ("batch-norm", EvaluationPhase.VALIDATION): ["Mean"],
    ("batch-norm-fixed", None): ["Mean"],
}


def _cases():
    for name in GRAPHS:
        for mode in MODES:
            yield pytest.param(name, mode, id=f"{name}-{mode.name.lower()}")


@pytest.mark.parametrize("name, mode", _cases())
def test_splits(name, mode):
    expected = EXPECTED.get((name, mode), EXPECTED.get((name, None)))
    with use_backend(TORCH):
        graph = GRAPHS[name]()
        graph.setup()
        if isinstance(expected, str):
            with pytest.raises(ValueError, match=expected):
                Splits.of(graph, mode)
            return
        splits = Splits.of(graph, mode)
    assert len(splits.dims) == 1
    assert sorted(type(key[1]).__name__ for key in splits.combining) == expected


def test_every_graph_has_an_expectation():
    assert {name for name, _ in EXPECTED} == set(GRAPHS)
