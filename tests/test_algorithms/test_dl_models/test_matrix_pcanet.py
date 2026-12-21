"""Test matrix of PCANet: normalization × backend.

A PCANet maps functions f on a grid to functions u on the grid, through
an FCN between their principal components. Set up in a graph, it fits
its PCAs (and normalizations) to the training data; then

- its output is u on the grid, the target of an MSE constraint;
- its PCA of the outputs, back and forth, reproduces u (the data has
  fewer components than kept);
- a few training steps lower the loss.
"""

from __future__ import annotations

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS

import qewton
from qewton.backends import use_backend
from qewton.optim.base import EvaluationPhase

N, N_X, COMPONENTS = 200, 32, 8


def _data():
    """f with 5 random coefficients and its integral u (rank ≤ 6 each)."""
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, N_X)
    c = rng.normal(size=(N, 5))
    f = c[:, :1] * np.sin(2 * np.pi * x) + c[:, 1:2] * np.cos(2 * np.pi * x) + c[:, 2:3] * x
    f = f + c[:, 3:4] * x**2 + c[:, 4:5]
    u = np.concatenate([np.zeros((N, 1)), np.cumsum((f[:, 1:] + f[:, :-1]) / 2 * (x[1] - x[0]), 1)], 1)
    return f[:, :, None], u[:, :, None]


def _graph(backend, normalize):
    f, u = _data()
    F, U = qewton.Variable("f", 1), qewton.Variable("u", 1)
    config = lambda variable: qewton.DataConfiguration(  # noqa: E731
        qewton.BatchAxes(N), qewton.GeometryAxes(shape=(N_X,)), qewton.FeatureAxes(variable))
    with use_backend(backend):
        data = qewton.DataLoader(qewton.ArrayLikeDataSet(
            [backend.build_tensor(f, qewton.Float32), backend.build_tensor(u, qewton.Float32)],
            [config(F), config(U)]), batch_size=N, shuffle_data=False)
        model = qewton.PCANet(F, U, pca_n_input=COMPONENTS, pca_n_output=COMPONENTS, data_source_node=data,
                              fcn_hidden_layers=1, fcn_hidden_neurons=16, normalize_data=normalize)
        constraint = qewton.MSEConstraint()
    graph = qewton.Graph()
    graph.connect(data.get_output_port(F), model.input_ports[0])
    graph.connect(data.get_output_port(U), model.input_ports[1])
    graph.connect(model.output_ports[0], constraint.input_1)
    graph.connect(data.get_output_port(U), constraint.input_2)
    return graph, model, constraint, u


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("normalize", [True, False], ids=["normalized", "raw"])
def test_pcanet(backend, normalize, tmp_path):
    backend.random.set_seed(0)
    graph, model, constraint, u = _graph(backend, normalize)
    graph.setup()
    graph.run(EvaluationPhase.TRAIN)
    assert tuple(graph.value_of(model.output_ports[0]).shape) == u.shape

    values = backend.build_tensor(u, qewton.Float32)
    if normalize:
        values = model.normalize_output(values)
    back = model.inverse_pca(model.output_pca(values)[0])
    if normalize:
        back = model.inverse_normalization(back)
    np.testing.assert_allclose(backend.to_numpy(back), u, rtol=1e-3, atol=1e-4 * np.abs(u).max())

    first = float(backend.to_numpy(constraint.get_loss(graph, False)))
    phase = qewton.optim.OptimizationPhase(qewton.optim.Adam(backend=backend), 1e-2, 20)
    qewton.optim.GraphBasedTrainer([phase], [graph], [constraint], save_path=str(tmp_path),
                                   enable_logging=False).run(show_progress=False)
    graph.run(EvaluationPhase.TRAIN)
    assert float(backend.to_numpy(constraint.get_loss(graph, False))) < first
