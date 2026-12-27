"""Moving nodes, graphs and what they hold to another backend
(`Node.to`, `Graph.to`, `qewton.backends.moving`)."""

import pickle

import numpy as np
import pytest

from qewton.algorithms.building_blocks.math import Add, Square
from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.algorithms.building_blocks.state import StateNode
from qewton.backends import BackendData, NumPyBackend
from qewton.backends.moving import backend_data_of
from qewton.config.axes import AxesDim, BatchAxes, FeatureAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.devices import cpu
from qewton.config.errors import DataConfigMismatchError
from qewton.config.variables import Variable
from qewton.data.dataloaders.data_loader import DataLoader
from qewton.data.dataloaders.sampler.grid_sampler import GridSampler
from qewton.data.dataloaders.sampler.product_sampler import ProductSampler
from qewton.data.dataloaders.sampler.random_sampler import RandomUniformSampler
from qewton.data.datasets.array_data.base import ArrayLikeDataSet
from qewton.geometries.continuous.domains_1d.interval import Interval
from qewton.geometries.continuous.domains_2d.circle import Circle
from qewton.geometries.continuous.domains_2d.parallelogram import Parallelogram
from qewton.geometries.continuous.domains_2d.triangle import Triangle
from qewton.geometries.continuous.domains_3d.cylinder import Cylinder
from qewton.geometries.continuous.domains_3d.sphere import Sphere
from qewton.graphs.graphs import Graph
from qewton.graphs.nodes import Node
from tests.backend_registry import BACKENDS

# a computing backend other than NumPy to move from and back to
OTHER = [b for b in BACKENDS if b is not NumPyBackend]
pytestmark = pytest.mark.skipif(not OTHER, reason="needs a backend besides NumPy")
SOURCE = OTHER[0] if OTHER else None


def _squared_sum(backend):
    """a, b -> (a + b)^2, with a and b StateNodes."""
    a = StateNode(backend.build_tensor([1.0, 2.0]), name="a", backend=backend)
    b = StateNode(backend.build_tensor([3.0, 4.0]), name="b", backend=backend)
    add, square = Add(backend=backend), Square(backend=backend)
    graph = Graph()
    graph.connect(a.output, add.input_ports[0])
    graph.connect(b.output, add.input_ports[1])
    graph.connect(add.output_ports[0], square.input_ports[0])
    graph.setup()
    return graph, a, b, square.output_ports[0]


def test_a_moved_graph_computes_in_the_new_backend():
    graph, a, _, out = _squared_sum(SOURCE)
    graph.run()

    graph.to(backend=NumPyBackend)
    graph.run()

    assert isinstance(graph.value_of(out), np.ndarray)
    np.testing.assert_allclose(graph.value_of(out), [16.0, 36.0])
    assert graph.config_of(out).dtype is np.ndarray
    assert isinstance(a.initial_value, np.ndarray)  # reset() returns to it


def test_moving_back_gives_the_same_values():
    graph, *_, out = _squared_sum(SOURCE)
    graph.to(backend=NumPyBackend)
    graph.to(backend=SOURCE)
    graph.run()
    assert isinstance(graph.value_of(out), SOURCE.default_dtype)
    np.testing.assert_allclose(SOURCE.to_numpy(graph.value_of(out)), [16.0, 36.0])


def test_a_device_equal_but_not_the_same_object_moves():
    """Devices compare by value: one unpickled in another process (a
    spawned worker, a rank) is equal to, not the same object as, `cpu`."""
    graph, a, _, out = _squared_sum(SOURCE)
    unpickled = pickle.loads(pickle.dumps(cpu))
    assert unpickled == cpu and unpickled is not cpu

    graph.to(unpickled)
    graph.run()

    assert a.device == cpu
    np.testing.assert_allclose(SOURCE.to_numpy(graph.value_of(out)), [16.0, 36.0])


def test_a_node_moved_alone_no_longer_matches_its_neighbors():
    graph, _, b, out = _squared_sum(SOURCE)
    b.to(backend=NumPyBackend)
    with pytest.raises(DataConfigMismatchError):
        graph.run()
    b.to(backend=SOURCE)  # moved back, the graph matches again
    graph.run()
    np.testing.assert_allclose(SOURCE.to_numpy(graph.value_of(out)), [16.0, 36.0])


def test_a_graph_of_several_backends_needs_from_backend():
    graph, a, b, _ = _squared_sum(SOURCE)
    b.to(backend=NumPyBackend)
    with pytest.raises(ValueError, match="from_backend"):
        graph.to(backend=NumPyBackend)
    graph.to(backend=NumPyBackend, from_backend=SOURCE)
    assert a.backend is NumPyBackend and b.backend is NumPyBackend


class _Holder:
    """An object of Qewton's (by its module) that does not mark its data."""


_Holder.__module__ = "qewton.tests"


class _Marked(Node):
    data: BackendData[object]

    def __init__(self, data, backend):
        self.data = data
        self.unmarked = None
        super().__init__(backend=backend)

    def forward(self):
        return None


def test_only_marked_attributes_move():
    tensor = SOURCE.build_tensor([1.0])
    node = _Marked({"a": [tensor, 2]}, backend=SOURCE)
    node.unmarked = np.zeros(2)  # NumPy data of a node of another backend stays
    node.to(backend=NumPyBackend)
    assert isinstance(node.data["a"][0], np.ndarray) and node.data["a"][1] == 2
    assert node.unmarked is not None and node.backend is NumPyBackend


def test_a_tensor_left_in_an_unmarked_attribute_raises():
    node = _Marked(None, backend=SOURCE)
    node.unmarked = _Holder()
    node.unmarked.tensor = SOURCE.build_tensor([1.0])
    with pytest.raises(ValueError, match=r"_Marked\('_Marked'\)\.unmarked\.tensor"):
        node.to(backend=NumPyBackend)


def test_a_tensor_held_twice_stays_one_tensor():
    tensor = SOURCE.build_tensor([1.0])
    node = _Marked([tensor, tensor], backend=SOURCE)
    node.to(backend=NumPyBackend)
    assert node.data[0] is node.data[1]


def test_marks_are_inherited():
    assert backend_data_of(StateNode) == ("initial_value", "_value")

    class Sub(StateNode):
        extra: BackendData[object]

    assert backend_data_of(Sub) == ("initial_value", "_value", "extra")


def test_parameters_need_a_deep_learning_backend():
    with pytest.raises(ValueError, match="deep learning backend"):
        ParameterNode((2,), backend=SOURCE).to(backend=NumPyBackend)


def test_a_data_loader_moves_with_its_data_set_and_goes_on_in_order():
    X = Variable("x", 3)
    data = SOURCE.build_tensor(np.arange(30, dtype=np.float32).reshape(10, 3))
    data_set = ArrayLikeDataSet(data, DataConfiguration(BatchAxes(AxesDim(10)), FeatureAxes(X)))
    loader = DataLoader(data_set=data_set, batch_size=5, splitting_ratio=(1.0, 0.0, 0.0),
                        shuffle_data=False)
    square = Square(backend=SOURCE)
    graph = Graph()
    graph.connect(loader.output_ports[0], square.input_ports[0])
    graph.setup()
    graph.run()  # starts the next batch on the way

    graph.to(backend=NumPyBackend)
    graph.run()

    assert data_set.backend is NumPyBackend
    np.testing.assert_allclose(graph.value_of(loader.output_ports[0])[0], [15.0, 16.0, 17.0])


X, Y, Z, T = Variable("x", 1), Variable("y", 2), Variable("z", 3), Variable("t", 1)

GEOMETRIES = {
    "interval": lambda b: Interval(X, 0.0, 1.0, backend=b),
    "circle": lambda b: Circle(Y, [0.0, 0.0], 1.0, backend=b),
    "parallelogram": lambda b: Parallelogram(Y, [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], backend=b),
    "triangle": lambda b: Triangle(Y, [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], backend=b),
    "sphere": lambda b: Sphere(Z, [0.0, 0.0, 0.0], 1.0, backend=b),
    "cylinder": lambda b: Cylinder(Z, [0.0, 0.0, 0.0], 1.0, 2.0, backend=b),
    "union": lambda b: Circle(Y, [0.0, 0.0], 1.0, backend=b) + Circle(Y, [1.0, 0.0], 1.0, backend=b),
    "cut": lambda b: Circle(Y, [0.0, 0.0], 1.0, backend=b) - Circle(Y, [1.0, 0.0], 0.5, backend=b),
    "mesh": lambda b: Circle(Y, [0.0, 0.0], 1.0, backend=b).create_mesh(0.3),
}


@pytest.mark.parametrize("make", GEOMETRIES.values(), ids=GEOMETRIES.keys())
def test_samplers_move_with_their_geometry(make):
    geometry = make(SOURCE)
    geometry.boundary  # its boundary moves with it
    sampler = RandomUniformSampler(geometry, 5, backend=SOURCE)
    square = Square(backend=SOURCE)
    graph = Graph()
    graph.connect(sampler.output_ports[0], square.input_ports[0])
    graph.setup()
    graph.run()

    graph.to(backend=NumPyBackend)
    graph.run()

    assert geometry.backend is NumPyBackend and geometry.boundary.backend is NumPyBackend
    assert isinstance(graph.value_of(square.output_ports[0]), np.ndarray)


def test_a_product_sampler_moves_its_factors():
    sampler = ProductSampler(GridSampler(Interval(X, 0, 1, backend=SOURCE), 3, backend=SOURCE),
                             GridSampler(Interval(T, 0, 1, backend=SOURCE), 2, backend=SOURCE))
    square = Square(backend=SOURCE)
    graph = Graph()
    graph.connect(sampler.output_ports[0], square.input_ports[0])
    graph.setup()
    graph.run()

    graph.to(backend=NumPyBackend)
    graph.run()

    assert sampler.sampler_a.backend is NumPyBackend and sampler.sampler_b.backend is NumPyBackend
    assert graph.value_of(square.output_ports[0]).shape == (3, 2, 2)
