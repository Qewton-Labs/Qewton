"""Test matrix of compiled training: case × backend.

A training whose graphs run compiled (`GraphBasedTrainer(compile=True)`)
gives the weights of the same training run uncompiled, up to the rounding
of fused operations. Cases:

- `fcn-data`: data-driven MSE training of an FCN, with a smaller last batch
  (two batch shapes per phase);
- `fno-data`: an FNO, whose spectral layers compute with complex values;
- `pinn`: a PINN, whose regions are differentiated with respect to values.
"""

import warnings

import numpy as np
import pytest
import torch
from backend_registry import DL_BACKEND_PARAMS
from model_parameters import parameter_nodes

import qewton
from qewton.algorithms import FCN
from qewton.algorithms.dl_models.fno import FNO
from qewton.backends import use_backend
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes, GeometryAxes, Variable
from qewton.config import dtypes as qd
from qewton.config.devices import cpu, cuda
from qewton.constraints import MSEConstraint, PINNConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.graphs.pipelines import PINNPipeline
from qewton.optim import Adam, GraphBasedTrainer, OptimizationPhase

DEVICE = cuda(0) if torch.cuda.is_available() else cpu
X, U, F = Variable("x", 1), Variable("u", 1), Variable("f", 1)


def _config(values):
    """Batch, features and, for fields, a grid."""
    axes = [BatchAxes(values.shape[0]), FeatureAxes(shape=values.shape[1:2])]
    if values.ndim > 2:
        axes.append(GeometryAxes(shape=values.shape[2:]))
    return DataConfiguration(*axes)


def _loader(backend, inputs, targets, batch_size):
    configs = [_config(inputs), _config(targets)]
    data = [backend.build_tensor(inputs, qd.Float32), backend.build_tensor(targets, qd.Float32)]
    return DataLoader(ArrayLikeDataSet(data, configs, backend), batch_size, shuffle_data=False)


def _data_graph(backend, model, inputs, targets, batch_size):
    loader = _loader(backend, inputs, targets, batch_size)
    constraint = MSEConstraint()
    graph = qewton.Graph()
    graph.connect(loader.output_ports[0], model.input_ports[0])
    graph.connect(model.output_ports[0], constraint.input_1)
    graph.connect(loader.output_ports[1], constraint.input_2)
    return graph, constraint


def fcn_data(backend):
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (30, 2))
    model = FCN(in_neurons=2, hidden_neurons=16, out_neurons=1, n_hidden_layers=2)
    return model, *_data_graph(backend, model, x, np.sin(x[:, :1]), batch_size=20)


def fno_data(backend):
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (6, 2, 16))
    model = FNO(n_modes=(4,), in_channels=2, out_channels=1, hidden_channels=4, n_layers=1)
    return model, *_data_graph(backend, model, x, x[:, :1] ** 2, batch_size=3)


def pinn(backend):
    x = np.linspace(0, 1, 20).reshape(-1, 1)
    configs = [DataConfiguration(BatchAxes(20), FeatureAxes(X)), DataConfiguration(BatchAxes(20), FeatureAxes(F))]
    data = [backend.build_tensor(x, qd.Float32), backend.build_tensor(2 * x, qd.Float32)]
    loader = DataLoader(ArrayLikeDataSet(data, configs, backend), batch_size=20, shuffle_data=False)
    model = FCN(in_neurons=X, hidden_neurons=8, out_neurons=U, n_hidden_layers=1)

    def residual(u: U, f: F, x: X):  # type: ignore[valid-type]
        return u.gradient(x) - f

    constraint = PINNConstraint(residual, name="PINN")
    return model, PINNPipeline(loader, [model], constraint), constraint


CASES = {"fcn-data": fcn_data, "fno-data": fno_data, "pinn": pinn}


def _weights_after_training(backend, case, compile, tmp_path):
    backend.random.set_seed(0)
    with use_backend(backend):
        model, graph, constraint = CASES[case](backend)
    phase = OptimizationPhase(optimizer=Adam(backend=backend), lr=0.01, max_iterations=4)
    trainer = GraphBasedTrainer([phase], [graph], [constraint], device=DEVICE, save_path=str(tmp_path),
                                enable_logging=False, compile=compile)
    trainer.run(show_progress=False)
    return [np.asarray(backend.to_numpy(n.trainable_parameters.parameters)) for n in parameter_nodes(model)]


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("case", CASES)
def test_compiled_training(backend, case, tmp_path):
    eager = _weights_after_training(backend, case, False, tmp_path / "eager")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "torch.compile cannot compile")
        compiled = _weights_after_training(backend, case, True, tmp_path / "compiled")
    assert len(compiled) == len(eager) > 0
    for c, e in zip(compiled, eager):
        np.testing.assert_allclose(c, e, rtol=1e-4, atol=1e-5)
