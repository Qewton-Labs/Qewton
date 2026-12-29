"""Test matrix of nodes with derivative rules of their own (backends REQUIREMENTS R17):
case × backend.

Nodes: `Cube` (x³, a rule in backend operations), `CubeByNode` (its rule is a
node), and nodes of the NumPy backend in graphs of the others: `NumPySin` (a
rule in NumPy), `NumPySquare` (x², whose rule is a node with a rule, so it is
differentiated twice), `NumPySum`, `NumPyNoRule`.

- `rule-orders`: first and second derivatives through `Cube` and `CubeByNode`,
  the latter also in NumPy;
- `rule-in-nonlinear`: the same of the sine of `Cube`, `CubeByNode` and
  `NumPySquare`, whose cotangent depends on the output of the node;
- `numpy-first`, `numpy-second`: derivatives through `NumPySin` and,
  twice, through `NumPySquare`;
- `numpy-chain`: the same through several NumPy nodes, in a row and branched;
- `numpy-no-rule`: a NumPy node without rule runs and refuses derivatives;
- `graph-auto`: Gradient and Laplacian in AUTO mode on a path through
  `Cube` (backends choosing forward modes differentiate in reverse),
  eager and compiled;
- `graph-forward`: an explicit forward mode through `Cube` fails at setup;
- `graph-compiled-numpy`: a NumPy node inside a compiled region;
- `train-data`, `train-data-compiled`: an FCN followed by `NumPySin` trains
  to the weights of the FCN followed by the backend's sine;
- `train-pinn`, `train-pinn-compiled`: the gradient of `NumPySquare(FCN(x))`
  with respect to x in the loss, so training differentiates the rule.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS
from model_parameters import parameter_nodes

import qewton
from qewton.algorithms import FCN
from qewton.algorithms.building_blocks.custom_derivative import CustomDerivative
from qewton.algorithms.building_blocks.derivatives import Gradient, Laplacian
from qewton.algorithms.building_blocks.math import Sin
from qewton.backends import TensorType, use_backend
from qewton.backends.grad import DifferentiationMode
from qewton.backends.numpy.base import NumPyBackend
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes
from qewton.config import dtypes as qd
from qewton.config.devices import cpu
from qewton.constraints import MSEConstraint
from qewton.data import ArrayLikeDataSet, DataLoader
from qewton.graphs.control_nodes.graph_node import FromFunctionNode
from qewton.optim import Adam, GraphBasedTrainer, OptimizationPhase

X = np.linspace(-1.0, 1.0, 6).reshape(-1, 1)


class Cube(CustomDerivative):
    def forward(self, x: TensorType) -> TensorType:
        return x * x * x

    def vjp(self, x, y, cotangent):
        return 3.0 * x * x * cotangent


class CubeRule(CustomDerivative):
    """The rule of a cube as a node with a rule of its own."""

    def forward(self, x: TensorType, y: TensorType, c: TensorType) -> TensorType:
        return 3.0 * x * x * c

    def vjp(self, x, y, c, given, cotangent):
        return 6.0 * x * c * cotangent, None, 3.0 * x * x * cotangent


class CubeByNode(CustomDerivative):
    """x³ in the backend of the graph or in NumPy; its rule is a node."""

    def __init__(self, backend=None):
        super().__init__(backend=backend)
        self.vjp = CubeRule(backend=self.backend)

    def forward(self, x: TensorType) -> TensorType:
        return x * x * x


class NumPyNode(CustomDerivative):
    def __init__(self):
        super().__init__(backend=NumPyBackend)


class NumPySin(NumPyNode):
    def forward(self, x: np.ndarray) -> np.ndarray:
        return np.sin(x)

    def vjp(self, x, y, cotangent):
        return np.cos(x) * cotangent


class NumPyTwice(NumPyNode):
    def forward(self, x: np.ndarray, y: np.ndarray, c: np.ndarray) -> np.ndarray:
        return 2.0 * x * c

    def vjp(self, x, y, c, given, cotangent):
        return 2.0 * c * cotangent, None, 2.0 * x * cotangent


class NumPySquare(NumPyNode):
    """x² in NumPy; its rule 2·x·c is a node with a rule."""

    def __init__(self):
        super().__init__()
        self.vjp = NumPyTwice()

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x * x


class NumPySpread(NumPyNode):
    def forward(self, x: np.ndarray, z: np.ndarray, y: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return c, c

    def vjp(self, x, z, y, c, first, second, for_first, for_second):
        return None, None, None, for_first + for_second


class NumPySum(NumPyNode):
    def __init__(self):
        super().__init__()
        self.vjp = NumPySpread()

    def forward(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        return x + z


class NumPyNoRule(qewton.Node):
    def __init__(self):
        super().__init__(backend=NumPyBackend)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return x + 1.0


def _on_host(*nodes):
    """The nodes one after the other in a graph of the backend in use."""

    def function(x):
        for node in nodes:
            x = node(x)
        return x

    return FromFunctionNode(function, convert=True)


def _x(backend):
    return backend.build_tensor(X, qd.Float32)


def _first(backend, f, x):
    """f'(x) by the backend's reverse mode (elementwise f)."""
    return backend.grad.vjp(f, x)[1](backend.math.ones_like(x))


def _derivatives(backend, f, x):
    """f'(x) and f''(x) by the backend's reverse mode (elementwise f)."""
    return _first(backend, f, x), _first(backend, lambda z: _first(backend, f, z), x)


def _assert(backend, value, expected):
    np.testing.assert_allclose(np.asarray(backend.to_numpy(value), np.float64), expected, rtol=1e-5, atol=1e-6)


def rule_orders(backend):
    with use_backend(backend):
        nodes = [Cube(), CubeByNode(), _on_host(CubeByNode(NumPyBackend))]
    for node in nodes:
        first, second = _derivatives(backend, node, _x(backend))
        _assert(backend, first, 3 * X**2)
        _assert(backend, second, 6 * X)


def rule_in_nonlinear(backend):
    with use_backend(backend):
        nodes = {
            Cube(): (X**3, 3 * X**2, 6 * X), CubeByNode(): (X**3, 3 * X**2, 6 * X),
            _on_host(NumPySquare()): (X**2, 2 * X, np.full_like(X, 2.0)),
        }
    for node, (u, du, ddu) in nodes.items():
        first, second = _derivatives(backend, lambda x, node=node: backend.math.sin(node(x)), _x(backend))
        _assert(backend, first, np.cos(u) * du)
        _assert(backend, second, np.cos(u) * ddu - np.sin(u) * du**2)


def numpy_first(backend):
    with use_backend(backend):
        node = _on_host(NumPySin())
    _assert(backend, node(_x(backend)), np.sin(X))
    _assert(backend, _first(backend, node, _x(backend)), np.cos(X))
    with pytest.raises(Exception, match="Give a node as `vjp`"):  # a NumPy rule is not differentiated again
        _derivatives(backend, node, _x(backend))


def numpy_second(backend):
    with use_backend(backend):
        node = _on_host(NumPySquare())
    first, second = _derivatives(backend, node, _x(backend))
    _assert(backend, first, 2 * X)
    _assert(backend, second, np.full_like(X, 2.0))


def numpy_chain(backend):
    """x⁴ and x + x²: rules of several nodes, and a value read twice."""

    def branches(x):
        square = first(x)
        return total(square, second(square))

    with use_backend(backend):
        chain = _on_host(NumPySquare(), NumPySquare())
        first, second, total = NumPySquare(), NumPySquare(), NumPySum()
        branched = FromFunctionNode(branches, convert=True)
    for node, du, ddu in ((chain, 4 * X**3, 12 * X**2), (branched, 2 * X + 4 * X**3, 2 + 12 * X**2)):
        given, second_order = _derivatives(backend, node, _x(backend))
        _assert(backend, given, du)
        _assert(backend, second_order, ddu)


def numpy_no_rule(backend):
    with use_backend(backend):
        node = _on_host(NumPyNoRule())
    _assert(backend, node(_x(backend)), X + 1)
    with pytest.raises(Exception, match="has no derivative; give it a rule"):
        _first(backend, node, _x(backend))


def _cube_graph(backend, mode=DifferentiationMode.AUTO):
    """x -> Cube -> (Gradient, Laplacian) as one node."""
    with use_backend(backend):
        cube = Cube()
        return FromFunctionNode(lambda x: (Gradient(differentiation=mode)(cube(x), x),
                                           Laplacian(differentiation=DifferentiationMode.AUTO
                                                     if mode is DifferentiationMode.AUTO
                                                     else DifferentiationMode.FORWARD_OVER_REVERSE)(cube(x), x)),
                                backend=backend)


def graph_auto(backend):
    for compiled in (False, True):
        node = _cube_graph(backend)
        x = _x(backend)
        gradient, laplacian = node(x) if not compiled else backend.compile(lambda v: list(node(v[0])), True)([x])
        _assert(backend, gradient, 3 * X**2)
        _assert(backend, laplacian, 6 * X)


def graph_forward(backend):
    with pytest.raises(ValueError, match="reverse mode only"):
        node = _cube_graph(backend, DifferentiationMode.FORWARD)
        node(_x(backend))


def graph_compiled_numpy(backend):
    with use_backend(backend):
        node = _on_host(NumPySin())
    result = backend.compile(lambda v: [node(v[0]) * 2.0], False)([_x(backend)])[0]
    _assert(backend, result, 2 * np.sin(X))


def _loader(backend, x, target):
    configs = [DataConfiguration(BatchAxes(len(x)), FeatureAxes(shape=(1,))) for _ in range(2)]
    data = [backend.build_tensor(x, qd.Float32), backend.build_tensor(target, qd.Float32)]
    return DataLoader(ArrayLikeDataSet(data, configs, backend), batch_size=len(x), shuffle_data=False)


def _data_graph(backend, after):
    """loader -> FCN -> after -> MSE against a target without symmetry (with
    an odd target on symmetric points, gradients of biases vanish and Adam
    scales their rounding errors up to the learning rate)."""
    x = np.linspace(-0.3, 1, 16).reshape(-1, 1)
    loader = _loader(backend, x, np.sin(2 * x) * 0.5 + 0.2)
    model = FCN(in_neurons=1, hidden_neurons=8, out_neurons=1, n_hidden_layers=1)
    end = after()
    constraint = MSEConstraint()
    graph = qewton.Graph()
    graph.connect(loader.output_ports[0], model.input_ports[0])
    graph.connect(model.output_ports[0], end.input_ports[0], convert=True)
    graph.connect(end.output_ports[0], constraint.input_1, convert=True)
    graph.connect(loader.output_ports[1], constraint.input_2)
    return model, graph, constraint


class _Square(qewton.Node):
    def forward(self, x: TensorType) -> TensorType:
        return x * x


def _pinn_graph(backend, after):
    """loader -> FCN -> after = u; MSE of du/dx against cos(x)."""
    x = np.linspace(-1, 1, 16).reshape(-1, 1)
    loader = _loader(backend, x, np.cos(x))
    model = FCN(in_neurons=1, hidden_neurons=8, out_neurons=1, n_hidden_layers=1)
    end = after()
    gradient = Gradient()
    constraint = MSEConstraint()
    graph = qewton.Graph()
    graph.connect(loader.output_ports[0], model.input_ports[0])
    graph.connect(model.output_ports[0], end.input_ports[0], convert=True)
    graph.connect(end.output_ports[0], gradient.u_port, convert=True)
    graph.connect(loader.output_ports[0], gradient.x_port)
    graph.connect(gradient.output_ports[0], constraint.input_1)
    graph.connect(loader.output_ports[1], constraint.input_2)
    return model, graph, constraint


def _weights(backend, build, after, compile, tmp_path):
    backend.random.set_seed(0)
    with use_backend(backend):
        model, graph, constraint = build(backend, after)
    phase = OptimizationPhase(optimizer=Adam(), lr=0.01, max_iterations=5)
    trainer = GraphBasedTrainer([phase], [graph], [constraint], device=cpu, save_path=str(tmp_path),
                                enable_logging=False, compile=compile)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "torch.compile cannot compile")
        trainer.run(show_progress=False)
    return [np.asarray(backend.to_numpy(n.trainable_parameters.parameters)) for n in parameter_nodes(model)]


def _trains_as(build, own, reference, compile):
    def check(backend, tmp_path):
        weights = _weights(backend, build, own, compile, tmp_path / "own")
        expected = _weights(backend, build, reference, compile, tmp_path / "reference")
        assert len(weights) == len(expected) > 0
        for w, e in zip(weights, expected):
            np.testing.assert_allclose(w, e, rtol=1e-4, atol=1e-5)

    return check


CASES = {
    "rule-orders": rule_orders,
    "rule-in-nonlinear": rule_in_nonlinear,
    "numpy-first": numpy_first,
    "numpy-second": numpy_second,
    "numpy-chain": numpy_chain,
    "numpy-no-rule": numpy_no_rule,
    "graph-auto": graph_auto,
    "graph-forward": graph_forward,
    "graph-compiled-numpy": graph_compiled_numpy,
    "train-data": _trains_as(_data_graph, NumPySin, Sin, compile=False),
    "train-data-compiled": _trains_as(_data_graph, NumPySin, Sin, compile=True),
    "train-pinn": _trains_as(_pinn_graph, NumPySquare, _Square, compile=False),
    "train-pinn-compiled": _trains_as(_pinn_graph, NumPySquare, _Square, compile=True),
}


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("case", CASES)
def test_custom_derivative(backend, case, tmp_path):
    check = CASES[case]
    if case.startswith("train"):
        check(backend, tmp_path)
    else:
        check(backend)
