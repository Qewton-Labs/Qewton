"""Test matrix of compiled training: case × backend × compilation.

A training whose graphs run compiled (`GraphBasedTrainer(compile=...)`,
`Compilation.STEP` and `REGIONS`) gives the weights of the same training
run uncompiled, up to the rounding of fused operations. Cases:

- `fcn-data`: data-driven MSE training of an FCN, with a smaller last batch
  (`drop_last=False`: two batch shapes per phase, two compilations);
- `fno-data`: an FNO, whose spectral layers compute with complex values;
- `pinn`: a PINN, whose regions are differentiated with respect to values;
- `pinn-laplacian`: a PINN with second derivatives.

A step that cannot run as `STEP` runs as `REGIONS` with a warning; where
that happens is listed in `AS_REGIONS`.

Random draws inside a compiled step (a sampler) come from the keys of the
graph's seed: the same seed gives the same training, another seed another
one (the draws may differ from those of an uncompiled step). Parameters
set from outside between two steps (by a callback) are those the next
compiled step starts from.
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
from qewton.data import ArrayLikeDataSet, DataLoader, RandomUniformSampler
from qewton.geometries.continuous.domains_1d.interval import Interval
from qewton.graphs.pipelines import PINNPipeline
from qewton.optim import Adam, Compilation, GraphBasedTrainer, OptimizationPhase
from qewton.optim.trainer.callbacks.base_callback import Callback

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
    return DataLoader(ArrayLikeDataSet(data, configs, backend), batch_size, shuffle_data=False, drop_last=False)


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


def pinn_laplacian(backend):
    x = np.linspace(0, 1, 20).reshape(-1, 1)
    configs = [DataConfiguration(BatchAxes(20), FeatureAxes(X))]
    loader = DataLoader(ArrayLikeDataSet([backend.build_tensor(x, qd.Float32)], configs, backend),
                        batch_size=20, shuffle_data=False)
    model = FCN(in_neurons=X, hidden_neurons=8, out_neurons=U, n_hidden_layers=1)

    def residual(u: U, x: X):  # type: ignore[valid-type]
        return u.laplacian(x) + 1.0

    constraint = PINNConstraint(residual, name="PINN")
    return model, PINNPipeline(loader, [model], constraint), constraint


CASES = {"fcn-data": fcn_data, "fno-data": fno_data, "pinn": pinn, "pinn-laplacian": pinn_laplacian}

#: (backend, case) whose STEP runs as REGIONS on a GPU, with the reason
#: (none: every case compiles as a whole).
AS_REGIONS: dict[tuple[str, str], str] = {}


def _weights_after_training(backend, case, compile, tmp_path):
    backend.random.set_seed(0)
    with use_backend(backend):
        model, graph, constraint = CASES[case](backend)
    phase = OptimizationPhase(optimizer=Adam(backend=backend), lr=0.01, max_iterations=4)
    trainer = GraphBasedTrainer([phase], [graph], [constraint], device=DEVICE, save_path=str(tmp_path),
                                enable_logging=False, compile=compile)
    trainer.run(show_progress=False)
    return [np.asarray(backend.to_numpy(n.trainable_parameters.parameters)) for n in parameter_nodes(model)]


@pytest.mark.parametrize("compilation", [Compilation.STEP, Compilation.REGIONS], ids=lambda c: c.name)
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("case", CASES)
def test_compiled_training(backend, case, compilation, tmp_path):
    eager = _weights_after_training(backend, case, False, tmp_path / "eager")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = _weights_after_training(backend, case, compilation, tmp_path / "compiled")
    fell_back = any("torch.compile cannot compile the training step" in str(w.message) for w in caught)
    expected = compilation is Compilation.STEP and DEVICE != cpu and (backend.__name__, case) in AS_REGIONS
    assert fell_back == expected
    assert len(compiled) == len(eager) > 0
    for c, e in zip(compiled, eager):
        np.testing.assert_allclose(c, e, rtol=1e-4, atol=1e-5)


def _weights_with_sampler(backend, graph_seed, tmp_path):
    """The weights after a compiled PINN training on points of a sampler,
    with the model initialized alike and the graph seeded with `graph_seed`."""
    backend.random.set_seed(0)
    with use_backend(backend):
        model = FCN(in_neurons=X, hidden_neurons=8, out_neurons=U, n_hidden_layers=1)

        def residual(u: U, x: X):  # type: ignore[valid-type]
            return u.gradient(x) - 1.0

        constraint = PINNConstraint(residual, name="PINN")
        pipeline = PINNPipeline(RandomUniformSampler(Interval(X, 0.0, 1.0), n_points=16), [model], constraint)
    pipeline.seed(graph_seed)
    phase = OptimizationPhase(optimizer=Adam(backend=backend), lr=0.01, max_iterations=4)
    GraphBasedTrainer([phase], [pipeline], [constraint], device=DEVICE, save_path=str(tmp_path),
                      enable_logging=False, compile=True).run(show_progress=False)
    return np.concatenate([np.asarray(backend.to_numpy(n.trainable_parameters.parameters)).ravel()
                           for n in parameter_nodes(model)])


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_compiled_draws_follow_the_seed(backend, tmp_path):
    first = _weights_with_sampler(backend, 1, tmp_path / "first")
    again = _weights_with_sampler(backend, 1, tmp_path / "again")
    other = _weights_with_sampler(backend, 2, tmp_path / "other")
    np.testing.assert_array_equal(again, first)
    assert not np.allclose(other, first)


class _HalveParameters(Callback):
    """Halves the parameters of the phase after step `at` (None: never)."""

    def __init__(self, at: int | None) -> None:
        super().__init__()
        self.at = at

    def on_train_step_end(self, state) -> None:
        if state.iteration == self.at:
            parameters = state.current_optimization_phase.parameters
            parameters.assign([value * 0.5 for value in parameters.values()])


def _weights_with_halving(backend, compile, tmp_path, at: int | None = 2):
    backend.random.set_seed(0)
    with use_backend(backend):
        model, graph, constraint = fcn_data(backend)
    phase = OptimizationPhase(optimizer=Adam(backend=backend), lr=0.01, max_iterations=4)
    GraphBasedTrainer([phase], [graph], [constraint], device=DEVICE, save_path=str(tmp_path), enable_logging=False,
                      compile=compile, callbacks=[_HalveParameters(at)]).run(show_progress=False)
    return [np.asarray(backend.to_numpy(n.trainable_parameters.parameters)) for n in parameter_nodes(model)]


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_compiled_step_starts_from_parameters_set_outside(backend, tmp_path):
    eager = _weights_with_halving(backend, False, tmp_path / "eager")
    compiled = _weights_with_halving(backend, True, tmp_path / "compiled")
    unchanged = _weights_with_halving(backend, True, tmp_path / "unchanged", at=None)
    for c, e in zip(compiled, eager):
        np.testing.assert_allclose(c, e, rtol=1e-4, atol=1e-5)
    assert not all(np.allclose(c, u) for c, u in zip(compiled, unchanged))
