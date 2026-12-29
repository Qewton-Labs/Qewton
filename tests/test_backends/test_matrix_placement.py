"""Test matrix of where computations run (R10): library × run × device.

A graph of a data loader, a model and a loss computes on the device it is
placed on, also on a device that is not the library's default (the CPU, or
a GPU other than the first, while GPUs are visible): what nodes make
(constants, draws), the optimizer's state and a continued training's
state. Each case runs in a process of its own, as it watches the whole
library; the second of two runs is watched:

- TensorFlow: its placement log (`set_log_device_placement`) lists the
  operations it runs eagerly and their devices;
- JAX: its transfer guard refuses any copy between devices it was not
  told to make.

The expected result is the set of operations on another device (as
``op@device``); empty unless the table says otherwise.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

#: Runs: a graph run eager or compiled, also with one node (a sine) on another
#: device ("split"); a training continued (its second run) with an optimizer
#: and a compilation.
RUNS = ["run-eager", "run-compiled", "run-split-eager", "run-split-compiled", "train-none-adam", "train-regions-adam", "train-step-adam", "train-none-lbfgs"]

#: The devices: "cpu" or the second GPU ("cuda1"), neither the default of
#: a library while GPUs are visible.
DEVICES = ["cpu", "cuda1"]

LIBRARIES = ["tensorflow", "jax"]

#: Operations expected on another device, with the reason.
EXPECTED: dict[tuple[str, str, str], set[str]] = {
    # a continued training reads the optimizer's state of the previous run
    # to the host (`state_of`); reading Adam's variables is an operation,
    # L-BFGS holds plain tensors
    **{("tensorflow", run, "cuda1"): {"Identity@CPU:0"} for run in RUNS if run.endswith("-adam")},
    # the sine and the transfer to its device; compiled, in a function of its own
    **{("tensorflow", f"run-split-{mode}", device): {f"{op}@{other}" for op in ops}
       for mode, ops in {"eager": ("Identity", "Sin"), "compiled": ("Identity", "Sin", "function")}.items()
       for device, other in {"cpu": "GPU:1", "cuda1": "CPU:0"}.items()},
}


def _visible_gpus() -> int:
    try:
        import torch
    except ImportError:
        return 0
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("run", RUNS)
@pytest.mark.parametrize("library", LIBRARIES)
def test_placement(library, run, device):
    pytest.importorskip(library)
    if _visible_gpus() < 2:
        pytest.skip("needs two GPUs: the default device of the library must differ from the device placed on")
    env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "0", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    result = subprocess.run(
        [sys.executable, __file__, library, run, device], capture_output=True, text=True, timeout=900, env=env
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("FOREIGN ")]
    assert lines, result.stderr[-3000:]
    foreign = set(json.loads(lines[-1][len("FOREIGN "):]))
    assert foreign == EXPECTED.get((library, run, device), set())


def _case(library: str, run: str, device_name: str) -> list[str] | None:
    """Run the case in this process. JAX: the copies refused. TensorFlow:
    None; the watched run is marked in its placement log on stderr."""
    import tempfile
    import warnings

    import numpy as np

    if library == "tensorflow":
        import tensorflow as tf

        tf.debugging.set_log_device_placement(True)

    import qewton
    from qewton.algorithms import FCN
    from qewton.algorithms.building_blocks.math import Sin
    from qewton.backends import backend_named
    from qewton.backends.optim import Compilation
    from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
    from qewton.config import dtypes as qd
    from qewton.config.devices import cpu, cuda
    from qewton.constraints import MSEConstraint
    from qewton.data import ArrayLikeDataSet, DataLoader
    from qewton.optim import LBFGS, Adam, GraphBasedTrainer, OptimizationPhase

    warnings.simplefilter("ignore")
    backend = backend_named(library)
    device = {"cpu": cpu, "cuda1": cuda(1)}[device_name]
    x = np.random.default_rng(0).uniform(-1, 1, (64, 2))
    configs = [DataConfiguration(BatchAxes(64), FeatureAxes(shape=(2,))),
               DataConfiguration(BatchAxes(64), FeatureAxes(shape=(1,)))]
    data = [backend.build_tensor(x, qd.Float32, device), backend.build_tensor(np.sin(x[:, :1]), qd.Float32, device)]
    loader = DataLoader(ArrayLikeDataSet(data, configs, backend), 16, shuffle_data=False)
    model = FCN(in_neurons=2, hidden_neurons=8, out_neurons=1, n_hidden_layers=1, backend=backend)
    loss = MSEConstraint(backend=backend)
    graph = qewton.Graph()
    sine = Sin(backend=backend)
    if "split" in run:
        graph.connect(loader.output_ports[0], sine.input_ports[0])
        graph.connect(sine.output_ports[0], model.input_ports[0])
    else:
        graph.connect(loader.output_ports[0], model.input_ports[0])
    graph.connect(model.output_ports[0], loss.input_1)
    graph.connect(loader.output_ports[1], loss.input_2)
    graph.seed(0)
    if run.startswith("run"):
        graph.setup()
        graph.to(device)
        if "split" in run:
            sine.to(cuda(1) if device == cpu else cpu)
        once = lambda: graph.run(compiled=run.endswith("compiled"))  # noqa: E731
    else:
        _, compilation, optimizer = run.split("-")
        phase = OptimizationPhase({"adam": Adam, "lbfgs": LBFGS}[optimizer](), 0.01, 2)
        trainer = GraphBasedTrainer([phase], [graph], [loss], save_path=tempfile.mkdtemp(), enable_logging=False,
                                    compile=Compilation[compilation.upper()], device=device)
        once = lambda: trainer.run(show_progress=False)  # noqa: E731
    once()
    if library == "jax":
        import jax

        try:
            with jax.transfer_guard_device_to_device("disallow"):
                once()
        except Exception as error:  # noqa: BLE001  the refused copy, as the result
            return [f"{type(error).__name__}: {str(error)[:300]}"]
        return []
    print("=== WATCHED", file=sys.stderr, flush=True)
    once()
    print("=== END", file=sys.stderr, flush=True)
    return None


if __name__ == "__main__":
    library, run, device_name = sys.argv[1:4]
    if library == "jax":
        print("FOREIGN " + json.dumps(sorted(set(_case(library, run, device_name)))))
    elif os.environ.get("QEWTON_PLACEMENT_CHILD"):
        _case(library, run, device_name)
    else:
        # TensorFlow writes its placement log to the file descriptor of
        # stderr: the case runs in a child whose stderr this process reads
        import re

        child = subprocess.run(
            [sys.executable, __file__, library, run, device_name], capture_output=True, text=True,
            timeout=900, env={**os.environ, "QEWTON_PLACEMENT_CHILD": "1"},
        )
        if "=== END" not in child.stderr:
            print(child.stderr[-3000:], file=sys.stderr)
            sys.exit(1)
        watched = child.stderr.split("=== WATCHED", 1)[1].split("=== END", 1)[0]
        expected = "CPU:0" if device_name == "cpu" else "GPU:1"
        ops = re.findall(r"Executing op (\S+) in device \S+device:(\w+:\d+)", watched)
        ops = [("function" if op.startswith("__") else op, where) for op, where in ops]
        # inside compiled functions, placed when they are traced (in the first run)
        ops += re.findall(r"forward\.\S+: \((\w+)\): \S+device:(\w+:\d+)", child.stderr)
        print("FOREIGN " + json.dumps(sorted({f"{op}@{where}" for op, where in ops if where != expected})))
