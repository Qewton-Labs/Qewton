"""Test matrix of deterministic computing (`set_deterministic`): case ×
backend.

The test suite computes deterministically (`conftest.py`). Cases:

- `switch`: the library's own setting follows `set_deterministic`, off
  and on again;
- `repeated-training`: a training repeated from the same seed gives the
  same weights bit for bit (shuffled batches, random initialization).

Switching on after the GPU started warns
(`test_switching_on_after_the_gpu_started_warns`, in a new process).
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
from backend_registry import BACKEND_PARAMS
from model_parameters import parameter_nodes

import qewton
from qewton.algorithms import FCN
from qewton.backends import DeepLearningBackend, deterministic, set_deterministic, set_seed, use_backend
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config import dtypes as qd
from qewton.constraints import MSEConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.optim import Adam, GraphBasedTrainer, OptimizationPhase


def _torch_switch() -> bool:
    import torch

    return torch.are_deterministic_algorithms_enabled() and torch.backends.cudnn.deterministic


def _tensorflow_switch() -> bool:
    from tensorflow.python.framework import config

    return config.is_op_determinism_enabled()


def _jax_switch() -> bool:
    return "--xla_gpu_deterministic_ops=true" in os.environ.get("XLA_FLAGS", "").split()


#: Per backend, the library's own setting; None: always deterministic.
LIBRARY_SWITCH = {
    "NumPyBackend": None,
    "TorchBackend": _torch_switch,
    "TensorflowBackend": _tensorflow_switch,
    "JaxBackend": _jax_switch,
}


def switch(backend, tmp_path):
    library = LIBRARY_SWITCH[backend.__name__]
    assert deterministic()
    try:
        set_deterministic(False)
        assert not deterministic()
        assert library is None or not library()
    finally:
        set_deterministic(True)
    assert library is None or library()


def _weights_after_training(backend, tmp_path):
    set_seed(0)
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (32, 2))
    configs = [DataConfiguration(BatchAxes(32), FeatureAxes(shape=(2,))),
               DataConfiguration(BatchAxes(32), FeatureAxes(shape=(1,)))]
    data = [backend.build_tensor(x, qd.Float32), backend.build_tensor(np.sin(x[:, :1]), qd.Float32)]
    with use_backend(backend):
        loader = DataLoader(ArrayLikeDataSet(data, configs, backend), batch_size=8)
        model = FCN(in_neurons=2, hidden_neurons=16, out_neurons=1, n_hidden_layers=2)
        constraint = MSEConstraint()
    graph = qewton.Graph()
    graph.connect(loader.output_ports[0], model.input_ports[0])
    graph.connect(model.output_ports[0], constraint.input_1)
    graph.connect(loader.output_ports[1], constraint.input_2)
    phase = OptimizationPhase(optimizer=Adam(backend=backend), lr=0.01, max_iterations=6)
    GraphBasedTrainer([phase], [graph], [constraint], save_path=str(tmp_path),
                      enable_logging=False).run(show_progress=False)
    return [np.asarray(backend.to_numpy(n.trainable_parameters.parameters)) for n in parameter_nodes(model)]


def repeated_training(backend, tmp_path):
    if not issubclass(backend, DeepLearningBackend):
        pytest.skip("NumPy trains no models")
    first = _weights_after_training(backend, tmp_path / "first")
    second = _weights_after_training(backend, tmp_path / "second")
    assert len(first) == len(second) > 0
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


CASES = {"switch": switch, "repeated-training": repeated_training}


@pytest.mark.parametrize("backend", BACKEND_PARAMS)
@pytest.mark.parametrize("case", CASES)
def test_determinism(backend, case, tmp_path):
    CASES[case](backend, tmp_path)


#: Per backend, code that starts its GPU computing.
START_GPU = {
    "torch": "import torch; torch.ones(2, device='cuda') @ torch.ones(2, device='cuda')",
    "jax": "import jax.numpy as jnp; jnp.ones(2).sum().block_until_ready()",
}


@pytest.mark.slow
@pytest.mark.parametrize("library", START_GPU)
def test_switching_on_after_the_gpu_started_warns(library):
    pytest.importorskip(library)
    has_gpu = {
        "torch": "import torch; print(torch.cuda.is_available())",
        "jax": "import jax; print(any(d.platform != 'cpu' for d in jax.devices()))",
    }[library]
    probe = subprocess.run([sys.executable, "-c", has_gpu], capture_output=True, text=True, timeout=300)
    if probe.stdout.strip().splitlines()[-1:] != ["True"]:
        pytest.skip(f"{library} has no GPU")
    code = (
        f"import warnings; {START_GPU[library]}\n"
        "import qewton.backends as b\n"
        f"import qewton.backends.{library}.base\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    b.set_deterministic(True)\n"
        "print(any('Deterministic computing was switched' in str(w.message) for w in caught))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("CUBLAS_WORKSPACE_CONFIG", "XLA_FLAGS")}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert result.stdout.strip().splitlines()[-1:] == ["True"], result.stderr[-2000:]
