"""The state of an optimizer in torch's terms (`OptimBackend.state_of`,
`load_state`): an optimizer that loads the state of another, of the same
or another backend, takes the steps the other would have taken.

Each backend minimizes a fixed function of a real and a complex
parameter with its own step function (`step_function`, eager); k steps,
the state carried over, then k steps of the second optimizer give the
values of 2k steps of the first: exactly within a backend, up to the
rounding of the kernels across backends.
"""

import itertools

import numpy as np
import pytest
from backend_registry import DL_BACKENDS

from qewton.backends.optim import Compilation, RunInputs
from qewton.config import dtypes as qd

#: name -> (optimizer, options, learning rate)
CASES = {
    "adam": ("adam", {}, 0.05),
    "adam-amsgrad": ("adam", {"amsgrad": True, "weight_decay": 0.01}, 0.05),
    "sgd": ("sgd", {}, 0.02),
    "sgd-momentum": ("sgd", {"momentum": 0.9}, 0.02),
    "sgd-nesterov": ("sgd", {"momentum": 0.9, "nesterov": True, "weight_decay": 0.01}, 0.02),
    "lbfgs": ("lbfgs", {"max_iter": 3, "history_size": 2}, 0.2),
    "lbfgs-wolfe": ("lbfgs", {"max_iter": 3, "history_size": 2, "line_search_fn": "strong_wolfe"}, 1.0),
}
STEPS = 3
INPUTS = RunInputs([], [], [])
REAL = np.array([0.5, -1.0, 2.0], np.float32)
COMPLEX = np.array([[1 + 1j, -0.5j], [0.25, 2 - 1j]], np.complex64)


def _values(backend, real=REAL, complex_=COMPLEX):
    return [backend.param.initialize(backend.build_tensor(real, qd.Float32)),
            backend.param.initialize(backend.build_tensor(complex_, qd.Complex64))]


def _losses_of(backend):
    math = backend.math

    def losses_of(values, states, inputs):
        real, complex_ = values
        loss = math.sum((real - 1.0) ** 2 + 0.1 * real**4)
        loss = loss + math.sum(math.abs(complex_ - 0.5) ** 2)
        return {"loss": loss}, states

    return losses_of


class _Training:
    """An optimizer of `backend` and its step on its parameter values."""

    def __init__(self, backend, case, values=None):
        kind, options, lr = CASES[case]
        self.backend = backend
        self.values = values if values is not None else _values(backend)
        self.optimizer = getattr(backend.optim, kind)(self.values, lr, **options)
        self.step = backend.optim.step_function(self.optimizer, _losses_of(backend), Compilation.NONE)

    def run(self, steps):
        for _ in range(steps):
            _, self.values, _ = self.step(self.values, [], INPUTS)
        return self

    def arrays(self):
        return [np.asarray(self.backend.to_numpy(v)) for v in self.values]


def _moved(training, target, case):
    """A training of `target` going on from `training`: its values and its
    optimizer's state."""
    real, complex_ = training.arrays()
    moved = _Training(target, case, _values(target, real, complex_))
    target.optim.load_state(moved.optimizer, training.backend.optim.state_of(training.optimizer), moved.values)
    return moved


@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda b: b.__name__)
@pytest.mark.parametrize("case", CASES)
def test_the_state_carries_over_within_a_backend(backend, case):
    expected = _Training(backend, case).run(2 * STEPS).arrays()
    got = _moved(_Training(backend, case).run(STEPS), backend, case).run(STEPS).arrays()
    for g, e in zip(got, expected):
        np.testing.assert_allclose(g, e, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(("source", "target"), [
    pytest.param(a, b, id=f"{a.__name__}-{b.__name__}") for a, b in itertools.permutations(DL_BACKENDS, 2)])
@pytest.mark.parametrize("case", CASES)
def test_the_state_carries_over_to_another_backend(source, target, case):
    expected = _Training(source, case).run(2 * STEPS).arrays()
    got = _moved(_Training(source, case).run(STEPS), target, case).run(STEPS).arrays()
    for g, e in zip(got, expected):
        np.testing.assert_allclose(g, e, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda b: b.__name__)
def test_a_state_of_another_optimizer_is_refused(backend):
    adam = _Training(backend, "adam").run(1)
    sgd = _Training(backend, "sgd")
    with pytest.raises(ValueError, match="reset"):
        backend.optim.load_state(sgd.optimizer, backend.optim.state_of(adam.optimizer), sgd.values)


@pytest.mark.parametrize("backend", DL_BACKENDS, ids=lambda b: b.__name__)
def test_a_state_of_other_shapes_is_refused(backend):
    state = backend.optim.state_of(_Training(backend, "adam").run(1).optimizer)
    other = _Training(backend, "adam", _values(backend, np.zeros(4, np.float32)))
    with pytest.raises(ValueError, match="shapes"):
        backend.optim.load_state(other.optimizer, state, other.values)
