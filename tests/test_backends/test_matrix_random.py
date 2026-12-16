"""Test matrix of random numbers: distribution × check × mode × backend.

Samples are drawn after `set_seed(0)`, so every check is deterministic.
Checks: shape, default dtype (Float32 for real values, Int64 for integers),
device, the requested dtype, the support of the distribution, its mean
and variance within a statistical tolerance, and reproducibility after
`set_seed`. Modes: each backend's own generator, and portable mode, in
which every backend draws the same numbers (backends REQUIREMENTS R11) and distributions
sampled by rejection are not available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
import torch
from backend_registry import BACKEND_PARAMS

from qewton.backends import set_seed
from qewton.config import dtypes as qd
from qewton.config.devices import cpu, cuda

N = 100_000
DEVICES = [cpu] + ([cuda(0)] if torch.cuda.is_available() else [])


@dataclass
class Distribution:
    """`draw(random, n, **options)` draws n samples (`options` are dtype
    and device); `mean` and `var` are those of the distribution (of the
    component `column` of vectors); `support` checks a sample as NumPy array."""

    draw: Callable
    mean: float
    var: float
    integer: bool = False
    support: Callable = lambda x: np.isfinite(x).all()
    column: int | None = None

    def values(self, backend, sample) -> np.ndarray:
        """The sample (its component `column`) as NumPy array of floats."""
        x = np.asarray(backend.to_numpy(sample), dtype=np.float64)
        return x if self.column is None else x[:, self.column]


def _gumbel_moments(loc, scale):
    return loc + scale * np.euler_gamma, (math.pi * scale) ** 2 / 6


DISTRIBUTIONS = {
    "normal": Distribution(lambda r, n, **o: r.normal((n,), mean=1.0, std=2.0, **o), 1.0, 4.0),
    "standard_normal": Distribution(lambda r, n, **o: r.standard_normal((n,), **o), 0.0, 1.0),
    "uniform": Distribution(lambda r, n, **o: r.uniform((n,), low=-1.0, high=3.0, **o), 1.0, 16 / 12,
                            support=lambda x: ((x >= -1) & (x < 3)).all()),
    "randint": Distribution(lambda r, n, **o: r.randint(0, 10, shape=(n,), **o), 4.5, 99 / 12, integer=True,
                            support=lambda x: ((x >= 0) & (x < 10)).all()),
    "choice": Distribution(lambda r, n, **o: r.choice(5, shape=(n,), **o), 2.0, 2.0, integer=True,
                           support=lambda x: ((x >= 0) & (x < 5)).all()),
    "exponential": Distribution(lambda r, n, **o: r.exponential((n,), scale=2.0, **o), 2.0, 4.0,
                                support=lambda x: (x >= 0).all()),
    "binomial": Distribution(lambda r, n, **o: r.binomial(10, 0.3, shape=(n,), **o), 3.0, 2.1, integer=True,
                             support=lambda x: ((x >= 0) & (x <= 10)).all()),
    "poisson": Distribution(lambda r, n, **o: r.poisson(3.0, shape=(n,), **o), 3.0, 3.0, integer=True,
                            support=lambda x: (x >= 0).all()),
    "gamma": Distribution(lambda r, n, **o: r.gamma(2.0, scale=1.5, shape=(n,), **o), 3.0, 4.5,
                          support=lambda x: (x > 0).all()),
    "beta": Distribution(lambda r, n, **o: r.beta(2.0, 5.0, shape=(n,), **o), 2 / 7, 10 / (49 * 8),
                         support=lambda x: ((x > 0) & (x < 1)).all()),
    "lognormal": Distribution(lambda r, n, **o: r.lognormal(0.0, 0.5, shape=(n,), **o), math.exp(0.125),
                              (math.exp(0.25) - 1) * math.exp(0.25), support=lambda x: (x > 0).all()),
    "gumbel": Distribution(lambda r, n, **o: r.gumbel(1.0, 2.0, shape=(n,), **o), *_gumbel_moments(1.0, 2.0)),
    "multivariate_normal": Distribution(
        lambda r, n, **o: r.multivariate_normal(np.array([1.0, -1.0]), np.array([[2.0, 0.5], [0.5, 1.0]]),
                                                shape=(n,), **o), 1.0, 2.0, column=0),
}

CHECKS = ["shape", "default_dtype", "dtype", "device", "support", "moments", "seed"]

#: Distributions portable mode does not draw (sampled by rejection).
NOT_PORTABLE = {"binomial", "poisson", "gamma", "beta"}


@pytest.fixture(params=["native", "portable"])
def mode(request):
    """The mode of every backend's random numbers during a test."""
    set_seed(0, portable=request.param == "portable")
    yield request.param
    set_seed(0, portable=False)


def _sample(backend, name, **options):
    backend.random.set_seed(0)
    return DISTRIBUTIONS[name].draw(backend.random, N, **options)


#: (backend name, distribution, check) -> reason; strict xfail until fixed.
KNOWN_DEFECTS: dict[tuple[str, str, str], str] = {}

#: (backend name, test) -> reason, for the tests outside the matrix.
KNOWN_DEFECTS_OTHER: dict[tuple[str, str], str] = {}


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("name", list(DISTRIBUTIONS))
def test_distribution(backend, name, check, mode, request):
    if mode == "portable" and name in NOT_PORTABLE:
        pytest.skip("not drawn in portable mode (test_portable_mode_refuses_rejection_sampling)")
    reason = KNOWN_DEFECTS.get((backend.__name__, name, check))
    if reason is not None:
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))
    distribution = DISTRIBUTIONS[name]
    default = qd.Int64 if distribution.integer else qd.Float32

    if check == "shape":
        expected = (N,) if distribution.column is None else (N, 2)
        assert tuple(backend.math.shape(_sample(backend, name))) == expected
    elif check == "default_dtype":
        assert backend.dtype_of(_sample(backend, name)) is default
    elif check == "dtype":
        if name == "choice":
            pytest.skip("choice draws from the given values; it has no dtype")
        requested = qd.Int32 if distribution.integer else qd.Float64
        assert backend.dtype_of(_sample(backend, name, dtype=requested)) is requested
    elif check == "device":
        for device in DEVICES:
            if backend.__name__ == "NumPyBackend" and device != cpu:
                continue  # test_unsupported_device in test_matrix_tensors
            assert backend.device_of(_sample(backend, name, device=device)) == device
    elif check == "support":
        assert distribution.support(distribution.values(backend, _sample(backend, name)))
    elif check == "moments":
        x = distribution.values(backend, _sample(backend, name))
        assert abs(x.mean() - distribution.mean) < 6 * math.sqrt(distribution.var / N)
        assert abs(x.var() - distribution.var) < 0.05 * distribution.var
    elif check == "seed":
        first = np.asarray(backend.to_numpy(_sample(backend, name)))
        second = np.asarray(backend.to_numpy(_sample(backend, name)))
        np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_permutation(backend, mode, request):
    reason = KNOWN_DEFECTS_OTHER.get((backend.__name__, "permutation"))
    if reason is not None:
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))
    backend.random.set_seed(0)
    p = np.asarray(backend.to_numpy(backend.random.permutation(10)))
    np.testing.assert_array_equal(np.sort(p), np.arange(10))
    x = backend.build_tensor(np.arange(10.0), dtype=qd.Float32)
    q = np.asarray(backend.to_numpy(backend.random.permutation(x)))
    np.testing.assert_array_equal(np.sort(q), np.arange(10.0))


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_shuffle_returns_the_shuffled_tensor(backend, mode, request):
    """Tensors of JAX and TF cannot change, so shuffle returns its result."""
    reason = KNOWN_DEFECTS_OTHER.get((backend.__name__, "shuffle"))
    if reason is not None:
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))
    backend.random.set_seed(0)
    x = backend.build_tensor(np.arange(12.0).reshape(6, 2), dtype=qd.Float32)
    shuffled = np.asarray(backend.to_numpy(backend.random.shuffle(x, axis=0)))
    assert sorted(map(tuple, shuffled)) == sorted(map(tuple, np.arange(12.0).reshape(6, 2)))


#: orders in which steps ask for their numbers: counting up, alternating
#: trainings, a jump, the same step again (L-BFGS), back to the start
STEP_ORDERS = {
    "counting": [0, 1, 2, 3],
    "alternating": [0, 100, 1, 101, 2, 102],
    "jump": [5, 6, 50, 51],
    "repeated": [3, 3, 4, 4],
    "restart": [0, 1, 2, 0, 1],
    # more alternating trainings than TF keeps numbers of
    "many_alternating": [1000 * t + n for n in range(3) for t in range(12)],
}


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("order", list(STEP_ORDERS))
def test_fold_data_is_the_step_number(backend, order):
    """`fold_data(n)` holds n, in whatever order steps ask (TF counts on
    the device from recent numbers)."""
    for n in STEP_ORDERS[order]:
        assert int(np.asarray(backend.random.fold_data(n))) == n


def _installed():
    return [b.values[0] for b in BACKEND_PARAMS if b.values[0] is not None]


@pytest.mark.parametrize("name", sorted(set(DISTRIBUTIONS) - NOT_PORTABLE))
def test_portable_mode_draws_the_same_numbers_in_every_backend(name):
    set_seed(0, portable=True)
    try:
        samples = [np.asarray(b.to_numpy(DISTRIBUTIONS[name].draw(b.random, 1000))) for b in _installed()]
        with_key = []
        for backend in _installed():
            random = backend.random
            with random.keyed(random.fold_in(random.key(5), 3)):
                with_key.append(np.asarray(backend.to_numpy(DISTRIBUTIONS[name].draw(random, 100))))
    finally:
        set_seed(0, portable=False)
    for other in samples[1:]:
        np.testing.assert_array_equal(other, samples[0])
    for other in with_key[1:]:
        np.testing.assert_array_equal(other, with_key[0])


@pytest.mark.parametrize("name", sorted(NOT_PORTABLE))
def test_portable_mode_refuses_rejection_sampling(name):
    set_seed(0, portable=True)
    try:
        for backend in _installed():
            with pytest.raises(ValueError, match="Portable mode"):
                DISTRIBUTIONS[name].draw(backend.random, 10)
    finally:
        set_seed(0, portable=False)
