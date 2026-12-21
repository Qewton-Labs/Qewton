"""Test matrix of models across backends: model × check × backend.

Every model gets the same weights in every backend, drawn in NumPy for its
ParameterNodes in a fixed order. Checks:

- `forward_numpy`: the output equals a NumPy implementation (FCN), an
  anchor independent of every backend;
- `seeded_build`: two builds after the same `set_seed` give the same
  output (their nodes are initialized in the same order);
- `forward`, `laplacian`, `train`: output, the laplacian through a graph
  (FCN) and the weights after optimizer steps equal those of the reference
  backend (torch), so they apply to the other backends; `train` also
  compares the states (running statistics of the UNet's batch norms);
- `save_load`: a saved and loaded model computes the same output in its
  backend.

Saving and loading of the models of the library (torch) is
`tests/test_saving/test_matrix_saving.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS
from model_parameters import parameter_nodes, state_nodes

from qewton.backends import resolve_backend
from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.algorithms.dl_models.deeponet.deeponet_fcn import FCNDeepONet
from qewton.algorithms.dl_models.convolutions.cnn import UNet
from qewton.algorithms.dl_models.fcn import FCN
from qewton.algorithms.dl_models.fno import FNO
from qewton.backends import use_backend
from qewton.config import dtypes as qd
from qewton.config.data_configurations import DataConfiguration
from qewton.config.saving.callables import load, save
from qewton.graphs.control_nodes.graph_node import FromFunctionNode
from qewton.graphs.graphs import Graph
from qewton.graphs.nodes import Node, OutputPort
from qewton.optim import SGD, Adam, OptimizationPhase
from qewton.optim.parameters.trainable_parameters import TrainableParameters
from qewton.optim.trainer.function_trainer import FunctionBasedTrainer

REFERENCE = "TorchBackend"


class Values(Node):
    """A node providing a fixed value."""

    def __init__(self, value):
        super().__init__(name="values", backend=resolve_backend(value))
        self.value = value
        self._output_ports = [OutputPort(DataConfiguration.of_value(value), node=self, name="out")]

    def forward(self):
        return self.value


def _connected(model, backend, *inputs):
    graph = Graph()
    for value, port in zip(inputs, model.input_ports):
        graph.connect(Values(backend.build_tensor(value, dtype=qd.Float32)), port)
    graph.setup()
    return model


@dataclass
class Model:
    """`build(backend, inputs)` gives the model, created inside
    `use_backend(backend)`; `inputs(rng)` its NumPy inputs;
    `numpy_forward(weights, *inputs)` a NumPy implementation; `optimizer`
    the one of `train`."""

    build: Callable
    inputs: Callable
    numpy_forward: Callable | None = None
    optimizer: type = Adam


def _fcn_numpy(weights, x):
    for i in range(0, len(weights), 2):
        x = x @ weights[i] + weights[i + 1]
        if i + 2 < len(weights):
            x = np.tanh(x)
    return x


MODELS = {
    "fcn": Model(
        lambda backend, inputs: FCN(in_neurons=2, hidden_neurons=8, out_neurons=1, n_hidden_layers=2),
        lambda rng: (rng.uniform(-1, 1, (16, 2)),),
        _fcn_numpy,
    ),
    "fno": Model(
        lambda backend, inputs: FNO(n_modes=(4,), in_channels=2, out_channels=1, hidden_channels=4,
                                    n_layers=1),
        lambda rng: (rng.uniform(-1, 1, (3, 2, 16)),),
    ),
    "deeponet": Model(
        lambda backend, inputs: _connected(
            FCNDeepONet(trunk_input=2, branch_input=1, output=3, trunk_hidden_neurons=4,
                        branch_hidden_neurons=4, trunk_hidden_layers=1, branch_hidden_layers=1,
                        intermediate_neurons=3),
            backend, *inputs),
        lambda rng: (rng.uniform(-1, 1, (4, 6, 1)), rng.uniform(-1, 1, (4, 5, 2))),
    ),
    "unet": Model(
        lambda backend, inputs: UNet(in_channels=2, channels=(4, 8), out_channels=1,
                                     conv_kernel_size=(3, 3)),
        lambda rng: (rng.uniform(-1, 1, (2, 2, 8, 8)),),
        # the biases of convolutions before batch norms have a derivative of
        # zero up to rounding, which Adam scales up to steps of its rate
        optimizer=SGD,
    ),
}

CHECKS = ["forward_numpy", "seeded_build", "forward", "laplacian", "train", "save_load"]

#: The checks that apply to each model.
APPLIES = {
    "fcn": CHECKS,
    "fno": ["seeded_build", "forward", "train", "save_load"],
    "deeponet": ["seeded_build", "forward", "train", "save_load"],
    "unet": ["seeded_build", "forward", "train", "save_load"],
}

#: (backend name, model, check) -> reason; strict xfail until fixed.
KNOWN_DEFECTS: dict[tuple[str, str, str], str] = {}


def set_weights(backend, model, seed=0) -> list[np.ndarray]:
    """Draws the weights in NumPy and sets them; returns them."""
    rng = np.random.default_rng(seed)
    weights = []
    for node in parameter_nodes(model):
        current = node.trainable_parameters.parameters
        dtype = backend.dtype_of(current)
        shape = tuple(backend.math.shape(current))
        values = rng.normal(0, 0.5, shape)
        if dtype in (qd.Complex64, qd.Complex128):
            values = values + 1j * rng.normal(0, 0.5, shape)
        tensor = backend.param.initialize(tensor=backend.build_tensor(values, dtype=dtype))
        node.set_trainable_parameter(TrainableParameters(node, tensor))
        weights.append(values)
    return weights


def _run(backend, name, check, tmp_path):
    model_spec = MODELS[name]
    inputs = model_spec.inputs(np.random.default_rng(1))
    with use_backend(backend):
        model = model_spec.build(backend, inputs)
    if not model.inner_graph.sorted_nodes:
        model.setup()
    model.setup()
    weights = set_weights(backend, model)
    tensors = [backend.build_tensor(x, dtype=qd.Float32) for x in inputs]

    if check in ("forward", "forward_numpy"):
        return np.asarray(backend.to_numpy(model(*tensors))), weights, inputs
    if check == "save_load":
        save(model, tmp_path / "model", replace=True)
        loaded = load(tmp_path / "model")
        return [np.asarray(backend.to_numpy(m(*tensors))) for m in (model, loaded)], weights, inputs
    if check == "laplacian":
        def traced(x):
            return model(x).laplacian(x)

        return np.asarray(backend.to_numpy(FromFunctionNode(traced, backend=backend)(*tensors))), weights, inputs
    # train: three steps on the mean square of the output
    def loss(step, state):
        return backend.math.mean(model(*tensors) ** 2)

    trainer = FunctionBasedTrainer(OptimizationPhase(model_spec.optimizer(backend=backend), 0.01, 3), [loss], [model],
                                   enable_logging=False, save_path=str(tmp_path))
    trainer.run()
    trained = [np.asarray(backend.to_numpy(n.trainable_parameters.parameters)) for n in parameter_nodes(model)]
    states = [np.asarray(backend.to_numpy(n.value)) for n in state_nodes(model)]
    return trained + states, weights, inputs


def _cells():
    for name, checks in APPLIES.items():
        for check in checks:
            yield pytest.param(name, check, id=f"{name}-{check}")


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("name, check", list(_cells()))
def test_model(backend, name, check, tmp_path, request):
    reason = KNOWN_DEFECTS.get((backend.__name__, name, check))
    if reason is not None:
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))
    if check == "seeded_build":
        inputs = MODELS[name].inputs(np.random.default_rng(1))
        tensors = [backend.build_tensor(x, dtype=qd.Float32) for x in inputs]
        outputs = []
        for _ in range(2):
            backend.random.set_seed(0)
            with use_backend(backend):
                model = MODELS[name].build(backend, inputs)
            model.setup()
            outputs.append(np.asarray(backend.to_numpy(model(*tensors))))
        np.testing.assert_array_equal(outputs[0], outputs[1])
        return
    if check == "save_load":
        (original, loaded), _, _ = _run(backend, name, check, tmp_path)
        np.testing.assert_array_equal(loaded, original)
        return
    if check == "forward_numpy":
        result, weights, inputs = _run(backend, name, check, tmp_path)
        expected = MODELS[name].numpy_forward(weights, *inputs)
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)
        return
    if backend.__name__ == REFERENCE:
        pytest.skip(f"{REFERENCE} is the reference of this check")
    reference_backend = next(b.values[0] for b in DL_BACKEND_PARAMS if b.values[0] is not None
                             and b.values[0].__name__ == REFERENCE)
    result, _, _ = _run(backend, name, check, tmp_path)
    expected, _, _ = _run(reference_backend, name, check, tmp_path / "reference")
    for r, e in zip(result if isinstance(result, list) else [result], expected if isinstance(expected, list) else [expected]):
        np.testing.assert_allclose(r, e, rtol=1e-4, atol=1e-5)
