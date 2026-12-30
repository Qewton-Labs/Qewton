"""Test matrix of trainings placed over several ranks: backend × graph ×
optimizer × compilation (backends REQUIREMENTS R15, R22, T9; optim O1, O2).

Every graph trains 3 steps placed over 2 and 3 CPU ranks
(`GraphBasedTrainer(device=DataParallel(...))`), uncompiled, by regions
and as whole steps: the ranks start from the parameters of rank 0, and
each step averages the gradients over the ranks. On 3 ranks the parts of
a batch are of unequal size (8 samples: 3, 3, 2); in JAX, such steps run
eagerly, with a warning.
Every rank ends with the parameters and the recorded training and
validation losses of a training of its own on one device, up to rounding.
Each backend starts its ranks once for all graphs and optimizers (a rank
starts in 8–24 s); torch runs in the normal suite, JAX and TensorFlow with
`--slow`.

Called in one process, a placed trainer starts its ranks itself and then
holds the result of rank 0; what acts outside (the save directory, a
log) happens once, in the main process.
"""

import multiprocessing
import time

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS
from parallel_cases import (
    all_trained,
    failing_training,
    gpus,
    logged,
    measured,
    stop_after_training,
    trained,
    warnings_of_training,
)

from qewton.backends.parallel import run_on_ranks
from qewton.config.devices import cpu, cuda
from qewton.optim import Compilation

#: optimizer -> the absolute tolerance of the parameters and the relative
#: tolerance of the losses, with the reason.
TOLERANCE = {
    "adam": (1e-6, 1e-4),
    # The line search compares losses summed in another order on the ranks,
    # so its steps differ by rounding (JAX, 3 ranks, fcn-data: 1.1e-4 on a
    # machine with 56 cores, while a step of SGD agrees to 1e-9).
    "lbfgs": (1e-3, 1e-4),
}

#: (graph, optimizer) -> why its training is not compared.
EXCLUDED = {
    # Its line search turns rounding into different steps: on one rank
    # alone, the loss after 3 steps varies by 2e-3 with the number of CPU
    # threads. A step of SGD (the gradient) on 3 ranks agrees to 1e-7.
    ("cnn-data", "lbfgs"): "L-BFGS amplifies rounding on cnn-data",
    # On one rank alone, data changed by 1e-7 move the parameters after 3
    # steps by up to 1.8e-3 (JAX); with SGD and Adam by 1e-7.
    ("fno-data", "lbfgs"): "L-BFGS amplifies rounding on fno-data",
    # On one rank alone, data changed by 1e-7 move the parameters after 3
    # steps by up to 3.9e-3 (torch) and 1.8e-2 (JAX), ranks by 2.1e-3 and
    # 5.1e-3; Adam agrees.
    ("numpy-data", "lbfgs"): "L-BFGS amplifies rounding on numpy-data",
}


#: backend -> whether a step compiled as a whole warns of parts of
#: unequal size (it then runs eagerly), with the reason.
WARNS_OF_UNEQUAL_PARTS = {
    # one program over all ranks (`shard_map`): the same shapes on every rank
    "JaxBackend": True,
    # every rank compiles (records) its own step
    "TorchBackend": False,
    "TensorflowBackend": False,
}


def _marks(param) -> tuple:
    """The marks of a backend's cases: those other than torch are slow."""
    (backend,) = param.values
    return param.marks if backend.__name__ == "TorchBackend" else (*param.marks, pytest.mark.slow)


def _with_worlds():
    for param in DL_BACKEND_PARAMS:
        for world in (2, 3):
            yield pytest.param(param.values[0], world, marks=_marks(param), id=f"{param.id}-{world}")


@pytest.mark.parametrize("backend, world", _with_worlds())
def test_a_training_over_ranks_ends_as_a_training_on_one_rank(backend, world, tmp_path):
    expected = all_trained(backend, [cpu], str(tmp_path / "one"))
    results = run_on_ranks(
        all_trained, [cpu] * world, backend, args=(backend, [cpu] * world, str(tmp_path / "ranks")), timeout=1200
    )
    for rank, seen in enumerate(results):
        for (name, optimizer, compilation), (values, losses) in expected.items():
            if (name, optimizer) in EXCLUDED:
                continue
            seen_values, seen_losses = seen[name, optimizer, compilation]
            case = f"rank {rank}, {name}, {optimizer}, {compilation}"
            atol, rtol = TOLERANCE[optimizer]
            for value, seen_value in zip(values, seen_values, strict=True):
                np.testing.assert_allclose(seen_value, value, atol=atol, err_msg=case)
            assert seen_losses.keys() == losses.keys(), case
            for key, loss in losses.items():
                np.testing.assert_allclose(seen_losses[key], loss, rtol=rtol, err_msg=f"{case}, {key}")



@pytest.mark.parametrize(
    "backend", [pytest.param(*p.values, marks=_marks(p), id=p.id) for p in DL_BACKEND_PARAMS]
)
def test_a_trainer_starts_its_ranks_and_ends_as_on_one_rank(backend, tmp_path):
    values, losses = trained(backend, "fcn-data", "adam", [cpu], str(tmp_path / "one"))
    seen_values, seen_losses = trained(backend, "fcn-data", "adam", [cpu, cpu], str(tmp_path / "two"))
    for value, seen_value in zip(values, seen_values, strict=True):
        np.testing.assert_allclose(seen_value, value, atol=TOLERANCE["adam"][0])
    assert seen_losses.keys() == losses.keys()
    for key, loss in losses.items():
        np.testing.assert_allclose(seen_losses[key], loss, rtol=1e-4, err_msg=str(key))


@pytest.mark.parametrize("backend, world", _with_worlds())
def test_a_step_compiled_over_ranks_warns_of_unequal_parts(backend, world, tmp_path):
    results = run_on_ranks(
        warnings_of_training, [cpu] * world, backend, args=(backend, [cpu] * world, str(tmp_path)), timeout=900
    )
    expected = world == 3 and WARNS_OF_UNEQUAL_PARTS[backend.__name__]
    for rank, messages in enumerate(results):
        warned = any("parts of equal size" in message for message in messages)
        assert warned == expected, f"rank {rank}: {messages}"


def test_the_ranks_write_once_into_one_directory(tmp_path):
    """The directory taken (`run` exists: `run_1`) is chosen by the main
    process; the log has a header and a line per step."""
    from qewton.backends import backend_named

    (tmp_path / "run").mkdir()
    files = logged(backend_named("torch"), [cpu, cpu], str(tmp_path))
    assert files == {"run_1/training_logs.csv": 4}


@pytest.mark.slow
@pytest.mark.skipif(gpus() < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("compilation", ["REGIONS", "STEP"])
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_compiled_training_on_gpus_ends_as_on_one_gpu(backend, compilation, tmp_path):
    """NCCL inside the compiled step: in torch's recorded CUDA graph, in
    JAX's `shard_map`, in TensorFlow's replica."""
    compile = Compilation[compilation]
    values, losses = trained(backend, "cnn-data", "adam", [cuda(0)], str(tmp_path / "one"), compile)
    seen_values, seen_losses = trained(backend, "cnn-data", "adam", [cuda(0), cuda(1)], str(tmp_path / "two"), compile)
    for value, seen_value in zip(values, seen_values, strict=True):
        np.testing.assert_allclose(seen_value, value, atol=TOLERANCE["adam"][0])
    for key, loss in losses.items():
        np.testing.assert_allclose(seen_losses[key], loss, rtol=1e-4, err_msg=str(key))


@pytest.mark.slow
@pytest.mark.skipif(gpus() < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_rank_stops_at_once_after_a_compiled_training_on_gpus(backend, tmp_path):
    """torch's NCCL cannot end while a recorded step lives: the rank
    releases the trainer before it stops."""
    devices = [cuda(0), cuda(1)]
    seconds = run_on_ranks(stop_after_training, devices, backend, args=(backend, devices, str(tmp_path)), timeout=900)
    assert max(seconds) < 5, seconds


@pytest.mark.parametrize(
    "backend", [pytest.param(*p.values, marks=_marks(p), id=p.id) for p in DL_BACKEND_PARAMS]
)
def test_every_rank_measures_its_training(backend, tmp_path):
    """The measuring callbacks run on every rank (waiting for values
    without `sync_devices` in TensorFlow, which its strategy forbids); their
    reports hold the rows of every rank, also in a trainer that started its
    ranks."""
    results = run_on_ranks(measured, [cpu, cpu], backend, args=(backend, [cpu, cpu], str(tmp_path / "ranks")), timeout=900)
    started = measured(backend, [cpu, cpu], str(tmp_path / "started"))
    for rank, (info, ranks) in enumerate([*results, started]):
        assert info["Time per step [ms]"] > 0, rank  # memory is measured on GPUs only
        assert ranks["timing"] == (0, 1), rank
        assert set(ranks.values()) <= {(0, 1), ()}, rank  # empty: memory on a CPU
    _, alone = measured(backend, [cpu], str(tmp_path / "one"))
    assert set(alone.values()) <= {None, ()}


#: How rank 1 fails in step 2 -> what the trainer that started the ranks
#: raises. Rank 0 meanwhile waits in the collectives of step 3.
FAILURES = {
    "RAISES": (ValueError, "rank 1 failed in step 2"),
    "CRASHES": (RuntimeError, "Rank 1 ended with exit code 3"),
}


@pytest.mark.parametrize("failure", list(FAILURES))
@pytest.mark.parametrize(
    "backend", [pytest.param(*p.values, marks=_marks(p), id=p.id) for p in DL_BACKEND_PARAMS]
)
def test_a_failing_rank_ends_the_training_on_all_ranks(backend, failure, tmp_path):
    error, message = FAILURES[failure]
    start = time.monotonic()
    with pytest.raises(error, match=message):
        failing_training(backend, [cpu, cpu], str(tmp_path), failure)
    assert time.monotonic() - start < 120
    assert multiprocessing.active_children() == []


@pytest.mark.parametrize(
    "backend", [pytest.param(*p.values, marks=_marks(p), id=p.id) for p in DL_BACKEND_PARAMS]
)
def test_no_rank_outlives_a_training(backend, tmp_path):
    trained(backend, "fcn-data", "adam", [cpu, cpu], str(tmp_path))
    assert multiprocessing.active_children() == []
