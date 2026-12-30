"""Test matrix of trainings that go on over several ranks (optim O5):
backend × devices of the first run × devices of the second.

One trainer runs twice, with a phase per kind of optimizer state (Adam with
a schedule, SGD with momentum, L-BFGS). Wherever each run is placed, the
parameters equal those of two runs on one device: the optimizers go on from
where they stopped. Started by the trainer, the ranks end after each run;
under a launcher they run the whole script.
"""

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS
from parallel_cases import continued, gpus

from qewton.backends.parallel import run_on_ranks
from qewton.config.devices import cpu, cuda

ONE, RANKS = [cpu], [cpu, cpu]
#: Between the parameters of trainings on one device and over ranks.
ATOL = 1e-5

#: name -> the devices of each run.
CHANGES = {
    "ranks, then ranks": (RANKS, RANKS),
    "ranks, then one device": (RANKS, ONE),
    "one device, then ranks": (ONE, RANKS),
}


def _marks(param) -> tuple:
    """The marks of a backend's cases: those other than torch are slow."""
    (backend,) = param.values
    return param.marks if backend.__name__ == "TorchBackend" else (*param.marks, pytest.mark.slow)


BACKENDS = [pytest.param(*p.values, marks=_marks(p), id=p.id) for p in DL_BACKEND_PARAMS]


def _assert_equal(seen, expected):
    (seen_values, seen_steps), (values, steps) = seen, expected
    assert seen_steps == steps
    for seen_value, value in zip(seen_values, values, strict=True):
        np.testing.assert_allclose(seen_value, value, atol=ATOL)


@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_training_goes_on_wherever_it_ran(backend, change, tmp_path):
    expected = continued(backend, [ONE, ONE], str(tmp_path / "one"))
    _assert_equal(continued(backend, CHANGES[change], str(tmp_path / "seen")), expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_training_goes_on_under_a_launcher(backend, tmp_path):
    expected = continued(backend, [ONE, ONE], str(tmp_path / "one"))
    results = run_on_ranks(
        continued, RANKS, backend, args=(backend, [RANKS, RANKS], str(tmp_path / "seen")), timeout=600
    )
    for seen in results:
        _assert_equal(seen, expected)


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_optimizers_starting_anew_would_be_seen(backend, tmp_path):
    """The comparisons above tell a lost optimizer state: it changes the
    parameters by far more than their tolerance."""
    values, _ = continued(backend, [ONE, ONE], str(tmp_path / "one"))
    anew, _ = continued(backend, [ONE, ONE], str(tmp_path / "anew"), reset=True)
    assert max(np.abs(a - b).max() for a, b in zip(values, anew)) > 100 * ATOL


@pytest.mark.slow
@pytest.mark.skipif(gpus() < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_training_goes_on_over_gpus(backend, tmp_path):
    one, ranks = [cuda(0)], [cuda(0), cuda(1)]
    expected = continued(backend, [one, one, one], str(tmp_path / "one"))
    _assert_equal(continued(backend, [ranks, ranks, one], str(tmp_path / "seen")), expected)
