from qewton.algorithms.building_blocks import ParameterNode
from qewton.config.saving.callables import save, load
from qewton.algorithms.building_blocks import Abs, Add, Cos, Exp, Multiply, ReLU, Sin, Tanh
from qewton.algorithms.building_blocks import Reshape
from qewton.graphs.graphs import Graph
from qewton.backends import DEFAULT_DL_BACKEND, _backend_found


def test_simple_graph_save_and_load(tmp_path):
    if not _backend_found:
        return
    param_node = ParameterNode(
        shape=(2,), initial_value=DEFAULT_DL_BACKEND.build_tensor([1.0, 2.0])
    )
    add_node = Add()
    multiply_node = Multiply()
    relu_node = ReLU()
    reshape_node = Reshape(new_shape=(2, 3))
    graph = Graph()
    graph.connect(param_node, add_node.input_ports[1])
    graph.connect(add_node, multiply_node.input_ports[0])
    graph.connect(multiply_node, relu_node)
    graph.connect(relu_node, reshape_node)
    graph.setup()
    save_path = tmp_path / "graph_test"
    save(graph, save_path)
    loaded_graph = load(save_path)
    assert isinstance(loaded_graph, Graph)
    assert len(loaded_graph.nodes) == len(graph.nodes)
    for node in loaded_graph.nodes:
        for old_node in graph.nodes:
            if node.node_id == old_node.node_id:
                assert type(node) == type(old_node)
                break
    assert len(graph.incoming_edges) == len(loaded_graph.incoming_edges)


def test_a_graph_keeps_the_order_of_its_nodes(tmp_path):
    """The order of the nodes decides the order of the trainable parameters,
    and with it the rounding of L-BFGS: it is the order they were added in,
    in every run and after loading, not that of their addresses."""
    kinds = [Sin, ReLU, Exp, Tanh, Abs, Cos]
    nodes = [kind() for kind in kinds]
    graph = Graph()
    for a, b in zip(nodes, nodes[1:]):
        graph.connect(a, b)
    assert list(graph.nodes) == nodes
    save(graph, tmp_path / "graph")
    assert [type(n) for n in load(tmp_path / "graph").nodes] == kinds
