"""Training that goes on: a second `Trainer.run` continues the optimizers
(moments, L-BFGS history, schedules), also after the graph moved to
another backend (`Graph.to`), whose parameters the optimizers follow;
`reset_optimizers` starts them anew.

Two runs of k steps give the weights of one run of 2k steps: exactly in
one backend, up to the rounding of the backends' kernels across a move.
"""

import itertools
import warnings

import numpy as np
import pytest
from backend_registry import DL_BACKENDS
from model_parameters import parameter_nodes

import qewton
from qewton.algorithms import FCN
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config import dtypes as qd
from qewton.constraints import MSEConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.optim import GraphBasedTrainer, OptimizationPhase
from qewton.optim.trainer.optimizers.optimizers import LBFGS, SGD, Adam
from qewton.optim.trainer.optimizers.schedulers import StepLR
from qewton.optim.trainer.training_controllers import backend_of_parameters

STEPS = 3

#: name -> (optimizer class, its options, learning rate, with a schedule)
CASES = {
    "adam": (Adam, {}, 0.01, False),
    "adam-amsgrad": (Adam, {"amsgrad": True, "weight_decay": 0.01}, 0.01, False),
    "adam-schedule": (Adam, {}, 0.01, True),
    "sgd-momentum": (SGD, {"momentum": 0.9}, 0.05, False),
    "sgd-nesterov": (SGD, {"momentum": 0.9, "nesterov": True}, 0.05, True),
    "lbfgs": (LBFGS, {"max_iter": 4, "history_size": 3}, 0.5, False),
    "lbfgs-wolfe": (LBFGS, {"max_iter": 4, "history_size": 3, "line_search_fn": "strong_wolfe"}, 1.0, False),
}
EXACT = list(CASES)
LBFGS_CASES = [case for case in CASES if case.startswith("lbfgs")]


def _setup(backend, case, tmp_path, steps=STEPS):
    """An FCN fit to sin on one batch, and its trainer for `steps` steps."""
    optimizer, options, lr, scheduled = CASES[case]
    backend.random.set_seed(0)
    x = np.random.default_rng(0).uniform(-1, 1, (16, 2))
    configs = [DataConfiguration(BatchAxes(16), FeatureAxes(shape=(2,))),
               DataConfiguration(BatchAxes(16), FeatureAxes(shape=(1,)))]
    data = [backend.build_tensor(x, qd.Float32), backend.build_tensor(np.sin(x[:, :1]), qd.Float32)]
    loader = DataLoader(ArrayLikeDataSet(data, configs, backend), 16, shuffle_data=False)
    model = FCN(in_neurons=2, hidden_neurons=8, out_neurons=1, n_hidden_layers=1, backend=backend)
    constraint = MSEConstraint(backend=backend)
    graph = qewton.Graph()
    graph.connect(loader.output_ports[0], model.input_ports[0])
    graph.connect(model.output_ports[0], constraint.input_1)
    graph.connect(loader.output_ports[1], constraint.input_2)
    graph.seed(0)
    schedule = StepLR(step_size=2, gamma=0.5) if scheduled else None
    phase = OptimizationPhase(optimizer=optimizer(), lr=lr, max_iterations=steps,
                              optimizer_args=dict(options), lr_scheduler=schedule)
    trainer = GraphBasedTrainer([phase], [graph], [constraint], save_path=str(tmp_path),
                                enable_logging=False, compile=False)
    return model, graph, trainer


def _weights(model):
    return [np.asarray(n.backend.to_numpy(n.trainable_parameters.parameters)) for n in parameter_nodes(model)]


def _run(trainer):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trainer.run(show_progress=False)


def _twice_in_one_run(backend, case, tmp_path):
    model, _, trainer = _setup(backend, case, tmp_path, steps=2 * STEPS)
    _run(trainer)
    return _weights(model)


@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda b: b.__name__)
@pytest.mark.parametrize("case", EXACT)
def test_a_second_run_goes_on_from_the_first(backend, case, tmp_path):
    model, _, trainer = _setup(backend, case, tmp_path)
    _run(trainer)
    _run(trainer)
    for got, expected in zip(_weights(model), _twice_in_one_run(backend, case, tmp_path)):
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


def _lbfgs_counts(trainer):
    phase = trainer.optimization_phases[0]
    state = phase.progress.state
    return state.n_iter, state.func_evals, len(state.ro)


@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda b: b.__name__)
@pytest.mark.parametrize("case", LBFGS_CASES)
def test_lbfgs_goes_on_in_a_second_run(backend, case, tmp_path):
    _, _, trainer = _setup(backend, case, tmp_path)
    _run(trainer)
    n_iter, evals, _ = _lbfgs_counts(trainer)
    _run(trainer)
    again, more, history = _lbfgs_counts(trainer)
    assert again > n_iter and more > evals and history > 0
    trainer.reset_optimizers()
    _run(trainer)
    assert _lbfgs_counts(trainer)[0] <= n_iter + 1  # anew, as many as a first run


@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda b: b.__name__)
def test_reset_starts_the_optimizer_anew(backend, tmp_path):
    model, _, trainer = _setup(backend, "adam", tmp_path)
    _run(trainer)
    trainer.reset_optimizers()
    _run(trainer)
    continued = _twice_in_one_run(backend, "adam", tmp_path)
    assert any(not np.allclose(a, b, rtol=1e-5, atol=1e-6) for a, b in zip(_weights(model), continued))


@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda b: b.__name__)
def test_every_phase_runs_again(backend, tmp_path):
    _, _, trainer = _setup(backend, "adam", tmp_path)
    trainer.optimization_phases.append(OptimizationPhase(SGD(), lr=0.01, max_iterations=2))
    for runs in (1, 2):
        _run(trainer)
        assert trainer.train_state.iteration == runs * (STEPS + 2)


PAIRS = [pytest.param(a, b, id=f"{a.__name__}-{b.__name__}")
         for a, b in itertools.permutations(DL_BACKENDS, 2)]


@pytest.mark.parametrize(("source", "target"), PAIRS)
@pytest.mark.parametrize("case", LBFGS_CASES)
def test_lbfgs_goes_on_in_another_backend(source, target, case, tmp_path):
    _, graph, trainer = _setup(source, case, tmp_path)
    _run(trainer)
    n_iter, evals, history = _lbfgs_counts(trainer)
    graph.to(backend=target)
    _run(trainer)
    again, more, _ = _lbfgs_counts(trainer)
    assert again > n_iter and more > evals and history > 0


@pytest.mark.parametrize(("source", "target"), PAIRS)
@pytest.mark.parametrize("case", EXACT)
def test_training_goes_on_in_another_backend(source, target, case, tmp_path):
    model, graph, trainer = _setup(source, case, tmp_path)
    _run(trainer)
    graph.to(backend=target)
    _run(trainer)
    # the strong Wolfe line search amplifies the backends' different rounding:
    # within torch a change of 1e-7 in the weights grows to 4e-5 in 3 steps
    atol = 1e-3 if case == "lbfgs-wolfe" else 1e-4
    for got, expected in zip(_weights(model), _twice_in_one_run(source, case, tmp_path)):
        np.testing.assert_allclose(got, expected, rtol=1e-3, atol=atol)
    assert all(n.backend is target for n in parameter_nodes(model))


@pytest.mark.skipif(len(DL_BACKENDS) < 2, reason="needs two deep learning backends")
def test_parameters_of_several_backends_raise():
    values = [backend.build_tensor(np.zeros(2, dtype=np.float32)) for backend in DL_BACKENDS[:2]]
    with pytest.raises(ValueError, match="one optimizer optimizes parameters of one backend"):
        backend_of_parameters(values)
