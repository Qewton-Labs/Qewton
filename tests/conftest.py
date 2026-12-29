"""Settings for the whole test suite."""

import os

import pytest

#: One entry per NVIDIA GPU (Linux), read without starting CUDA.
_NVIDIA_GPUS = "/proc/driver/nvidia/gpus"


def _gpus_from(first: int, count: int) -> str:
    """The GPUs 0..count-1 in the order first, first+1, ... (wrapping)."""
    return ",".join(str((first + i) % count) for i in range(count))


if "PYTEST_XDIST_WORKER" in os.environ:
    # Parallel workers share the cores; one thread each avoids oversubscription.
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    # Workers spread over the GPUs: each sees all of them, its "first" GPU
    # (cuda(0)) another one. Set before a backend starts CUDA.
    gpus = len(os.listdir(_NVIDIA_GPUS)) if os.path.isdir(_NVIDIA_GPUS) else 0
    if gpus > 1 and "CUDA_VISIBLE_DEVICES" not in os.environ:
        worker = int(os.environ["PYTEST_XDIST_WORKER"].removeprefix("gw"))
        os.environ["CUDA_VISIBLE_DEVICES"] = _gpus_from(worker, gpus)
    import torch

    torch.set_num_threads(1)

# Every backend computes deterministically in the tests: set before the
# first computation, as the GPU libraries read it when they start.
from qewton.backends import set_deterministic  # noqa: E402

set_deterministic(True)


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true",
                     help="also run the tests marked slow (examples, tests in processes of their own)")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs only with --slow (the full suite)")


def pytest_collection_modifyitems(config, items):
    """Tests marked slow run only with `--slow`. NumPy has no CUDA device;
    combinations of a NumPy backend with a CUDA device are left out (that
    NumPy raises is tested in test_backends)."""
    slow = config.getoption("--slow")
    for item in items:
        if not slow and item.get_closest_marker("slow"):
            item.add_marker(pytest.mark.skip(reason="slow: run with --slow"))
        params = getattr(getattr(item, "callspec", None), "params", {})
        backend, device = params.get("backend"), params.get("device")
        if getattr(backend, "__name__", None) == "NumPyBackend" and "CUDA" in repr(device):
            item.add_marker(pytest.mark.skip(reason="NumPy has no CUDA device"))
