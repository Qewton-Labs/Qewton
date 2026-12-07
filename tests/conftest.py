"""Settings for the whole test suite."""

import os

import pytest

if "PYTEST_XDIST_WORKER" in os.environ:
    # Parallel workers share the cores; one thread each avoids oversubscription.
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    import torch

    torch.set_num_threads(1)

# Every backend computes deterministically in the tests: set before the
# first computation, as the GPU libraries read it when they start.
from qewton.backends import set_deterministic  # noqa: E402

set_deterministic(True)


def pytest_collection_modifyitems(items):
    """NumPy has no CUDA device; combinations of a NumPy backend with a CUDA
    device are left out (that NumPy raises is tested in test_backends)."""
    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        backend, device = params.get("backend"), params.get("device")
        if getattr(backend, "__name__", None) == "NumPyBackend" and "CUDA" in str(device):
            item.add_marker(pytest.mark.skip(reason="NumPy has no CUDA device"))
