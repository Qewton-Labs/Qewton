"""Backends in one process and outside `qewton.backends` (SPEC T6–T8).

- T6: the installed backends work in one process whatever is imported
  first (each order runs in a subprocess, since a crash kills it).
  TF and JAX reserve GPU memory as needed, not in advance.
- T7: Qewton imports while a backend library is missing.
- T8: no module outside `qewton.backends` imports a backend library or
  calls methods only tensors of one library have. Both scans compare with
  the places known today: a new place fails, and so does a fixed one until
  it is removed from the list.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import pathlib
import re
import subprocess
import sys

import pytest

SRC = pathlib.Path(__file__).parents[2] / "src" / "qewton"

LIBRARIES = ("torch", "tensorflow", "jax", "jaxlib", "optax", "keras", "triton")
INSTALLED = [lib for lib in ("torch", "tensorflow", "jax") if importlib.util.find_spec(lib) is not None]

TORCH_STEP = "import torch; torch.optim.Adam([torch.zeros(1, requires_grad=True)])"

#: Python code run in a subprocess; every case must exit cleanly.
IMPORT_ORDERS = {
    "qewton_first": f"import qewton, tensorflow, jax; {TORCH_STEP}",
    "tensorflow_first": f"import tensorflow; import qewton; {TORCH_STEP}",
    "jax_first": f"import jax; import qewton; {TORCH_STEP}",
    "tensorflow_torch_qewton": f"import tensorflow, torch; import qewton; {TORCH_STEP}",
    "tensorflow_first_compiled": "import tensorflow; import qewton, torch; "
                                 "torch.compile(lambda x: x.sin() * 2)(torch.ones(3))",
}

#: Case -> reason; strict xfail until fixed.
KNOWN_ORDER_DEFECTS: dict[str, str] = {}


def _run(code: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)


@pytest.mark.slow
@pytest.mark.skipif(not {"torch", "tensorflow", "jax"} <= set(INSTALLED), reason="needs torch, TensorFlow and JAX")
@pytest.mark.parametrize("case", list(IMPORT_ORDERS))
def test_backends_work_in_any_import_order(case, request):
    if case in KNOWN_ORDER_DEFECTS:
        request.applymarker(pytest.mark.xfail(strict=True, reason=KNOWN_ORDER_DEFECTS[case]))
    result = _run(IMPORT_ORDERS[case])
    assert result.returncode == 0, result.stderr[-2000:]


#: Python code printing the GPU memory (GB) the backend reserves for a
#: small tensor on GPU 0, from the free memory CUDA reports.
GPU_MEMORY = {
    "tensorflow": "import qewton.backends.tensorflow.base, tensorflow as tf\n"
                  "with tf.device('/GPU:0'): (tf.ones(1000) + 1).numpy()\n",
    "jax": "import qewton.backends.jax.base, jax, jax.numpy as jnp\n"
           "jax.device_put(jnp.ones(1000), jax.devices('gpu')[0]).block_until_ready()\n",
}


def _has_gpu() -> bool:
    if importlib.util.find_spec("cuda") is None:
        return False
    from cuda.bindings import runtime

    error, count = runtime.cudaGetDeviceCount()
    return error == runtime.cudaError_t.cudaSuccess and count > 0


@pytest.mark.slow
@pytest.mark.parametrize("library", list(GPU_MEMORY))
def test_backend_reserves_gpu_memory_as_needed(library):
    """D8: TF grows its GPU memory, JAX does not preallocate, unless the
    user configured it. The share of the GPU taken while the process starts:
    preallocated, TF takes about 95 %, JAX 75 %; grown, well below 1 %. The
    free memory is that of the whole GPU, so a quarter leaves room for
    other processes on it (e.g. other test workers)."""
    if library not in INSTALLED or not _has_gpu():
        pytest.skip(f"needs {library} and a GPU")
    code = (
        "from cuda.bindings import runtime\n"
        "runtime.cudaSetDevice(0); _, before, total = runtime.cudaMemGetInfo()\n"
        f"{GPU_MEMORY[library]}"
        "print((before - runtime.cudaMemGetInfo()[1]) / total)\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("TF_FORCE_GPU_ALLOW_GROWTH", "XLA_PYTHON_CLIENT_PREALLOCATE")}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env=dict(env, TF_CPP_MIN_LOG_LEVEL="3"), timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    assert float(result.stdout.split()[-1]) < 0.25


@pytest.mark.slow
@pytest.mark.parametrize("library", LIBRARIES[:3])
def test_qewton_imports_without(library):
    code = (
        f"import sys; sys.modules[{library!r}] = None\n"
        "import qewton, qewton.algorithms, qewton.graphs, qewton.optim, qewton.data\n"
        "from qewton.backends import registered_backends\n"
        f"assert all({library!r} not in b.__module__ for b in registered_backends())\n"
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr[-2000:]


def _modules_outside_backends():
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        if not relative.startswith("backends/"):
            yield relative, path.read_text()


#: Modules outside `backends` that import a backend library today (TASKS W3).
KNOWN_IMPORTS: dict[str, set[str]] = {}

#: Methods only tensors of one library have; `.device` and `.dtype` are left
#: out since configurations and geometries have attributes of these names.
TENSOR_METHODS = re.compile(r"\.(detach|item|cpu|cuda|numpy|numel|element_size|requires_grad_)\(|\.requires_grad\s*=")

#: Modules outside `backends` that call such methods today (TASKS W3).
KNOWN_TENSOR_METHODS: set[str] = set()


def test_no_backend_library_is_imported_outside_backends():
    found = {}
    for relative, text in _modules_outside_backends():
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                if name.split(".")[0] in LIBRARIES:
                    found.setdefault(relative, set()).add(name.split(".")[0])
    assert found == KNOWN_IMPORTS


def test_no_library_specific_tensor_method_is_called_outside_backends():
    found = {relative for relative, text in _modules_outside_backends() if TENSOR_METHODS.search(text)}
    assert found == KNOWN_TENSOR_METHODS
