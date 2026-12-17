from typing import Annotated, Generic

from qewton.algorithms.building_blocks.math import MatMul, Add, Multiply
from qewton.algorithms.building_blocks.creation import Identity
from qewton.algorithms.building_blocks.initializers import Fans, Initializer, XavierNormal, Zeros
from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.backends import DeepLearningBackend, TensorType
from qewton.config.data_configurations import DataConfiguration as DC
from qewton.config.axes import EllipsisAxes, FeatureAxes, AxesDim
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.graphs.graphs import Graph
from qewton.graphs.control_nodes.graph_node import FusedGraphNode, GraphNode
from qewton.backends.selection import backend_or_in_use


class FunctionalLinear(FusedGraphNode, Generic[TensorType]):
    """The affine map `x @ weight + bias` of given weights: a matrix product
    and a sum as inner graph, run as one operation (`backend.nn.linear`,
    `addmm` in torch).

    Args:
        name (str): Name of the node. Defaults to "functional_linear".
        bias (bool): Whether a bias is added. Defaults to True.
        backend (type[DeepLearningBackend[TensorType]]): The deep learning
            backend. Defaults to the backend in use.
    """

    ell_ax = EllipsisAxes()
    dim_1 = AxesDim(None)
    dim_2 = AxesDim(None)

    def __init__(
        self,
        name="functional_linear",
        bias=True,
        backend: type[DeepLearningBackend[TensorType]] | None = None,
    ):
        backend = backend_or_in_use(backend)
        self.matmul_node = MatMul(backend=backend)
        self.add_node = Add(backend=backend)
        graph = Graph()
        in_ports = [self.matmul_node.input_ports[0], self.matmul_node.input_ports[1]]
        if bias:
            graph.connect(self.matmul_node.output_ports[0], self.add_node.input_ports[0])
            output_port = self.add_node.output_ports[0]
            in_ports.append(self.add_node.input_ports[1])
        else:
            graph.add_node(self.matmul_node)
            output_port = self.matmul_node.output_ports[0]

        super().__init__(
            graph=graph,
            input_ports=in_ports,
            output_ports=[output_port],
            name=name,
            backend=backend,
        )
        self.input = self.input_ports[0]
        self.weight = self.input_ports[1]
        if bias:
            self.bias = self.input_ports[2]
        self.output = self.output_ports[0]

    def forward(
        self,
        x: Annotated[TensorType, DC(ell_ax, FeatureAxes(shape=(dim_1,)))],
        weight: Annotated[TensorType, DC(EllipsisAxes(), FeatureAxes(shape=(dim_1, dim_2)))],
        bias: Annotated[TensorType, DC(EllipsisAxes(), FeatureAxes(shape=(dim_2,)))] = None,
    ) -> Annotated[TensorType, DC(ell_ax, FeatureAxes(shape=(dim_2,)))]:
        if bias is None:
            return super().forward(x, weight)
        return super().forward(x, weight, bias)

    def fused_forward(self, x, weight, bias=None):
        return self.backend.nn.linear(x, weight, bias)


class Linear(GraphNode, Generic[TensorType]):
    """A node representing an linear deep learning layer

    Args:
        in_neurons (int | HyperParameter): The number of input neurons.
        out_neurons (int | HyperParameter): The number of output neurons.
        bias (bool): Whether to include a bias term. Defaults to True.
        weight_init: How the weights are drawn; for a layer followed by an
            activation, `weight_init_before(activation)`.
        bias_init: How the bias is drawn.
        name (str): Name of the node. Defaults to "linear".
        backend (type[DeepLearningBackend[TensorType]]): The deep learning backend
            to use. Defaults to the backend in use.
    """

    #: The weights have the shape (in, out).
    FANS = Fans(inputs=0, outputs=1)

    def __init__(
        self,
        in_neurons: int | HyperParameter,
        out_neurons: int | HyperParameter,
        bias=True,
        weight_init: Initializer = XavierNormal(),
        bias_init: Initializer = Zeros(),
        name="linear",
        backend: type[DeepLearningBackend[TensorType]] | None = None,
    ):
        backend = backend_or_in_use(backend)
        self.ellipsis_axes: (
            EllipsisAxes  # defined in x_data_config to allow usage in multiple graphs
        )
        self.weight = ParameterNode(
            (in_neurons, out_neurons), init=weight_init, fans=self.FANS, name="weight", backend=backend
        )
        if bias:
            self.bias = ParameterNode((out_neurons,), init=bias_init, name="bias", backend=backend)
        self.functional_linear_node = FunctionalLinear(bias=bias, backend=backend)

        graph, input, output = self._build_graph(bias=bias, backend=backend)

        super().__init__(
            graph=graph,
            input_ports=[input],
            output_ports=[output],
            name=name,
            backend=backend,
        )
        self.input = self.input_ports[0]
        self.output = self.output_ports[0]

    def _build_graph(self, bias: bool, backend: type[DeepLearningBackend[TensorType]]):
        graph = Graph()
        graph.connect(self.weight, self.functional_linear_node.weight)
        if bias:
            graph.connect(self.bias, self.functional_linear_node.bias)
        return (
            graph,
            self.functional_linear_node.input,
            self.functional_linear_node.output,
        )

    def x_data_config(self):
        self.ellipsis_axes = EllipsisAxes()
        return DC(
            self.ellipsis_axes,
            FeatureAxes(shape=(AxesDim(self.weight.shape[0]),)),
            dtype=self.weight.backend.default_dtype,
        )

    def out_data_config(self):
        return DC(
            self.ellipsis_axes,
            FeatureAxes(shape=(AxesDim(self.weight.shape[1]),)),
            dtype=self.weight.backend.default_dtype,
        )

    def forward(
        self, x: Annotated[TensorType, x_data_config]
    ) -> Annotated[TensorType, out_data_config]:
        return super().forward(x)


class Quadratic(Linear[TensorType]):
    """A node representing an quadratic deep learning layer of the form
    W_1*x (*) W_2*x + W_1*x + b. Here (*) means the hadamard product of
    two vectors (element-wise multiplication). W_1, W_2 are weight matrices
    and b is a bias vector.
    """

    def __init__(
        self,
        in_neurons: int | HyperParameter,
        out_neurons: int | HyperParameter,
        bias=True,
        weight_init: Initializer = XavierNormal(),
        bias_init: Initializer = Zeros(),
        name="quadratic",
        backend: type[DeepLearningBackend[TensorType]] | None = None,
    ):
        backend = backend_or_in_use(backend)
        self.weight_2 = ParameterNode(
            (in_neurons, out_neurons), init=weight_init, fans=self.FANS, name="weight_2", backend=backend
        )
        super().__init__(
            in_neurons=in_neurons,
            out_neurons=out_neurons,
            bias=bias,
            weight_init=weight_init,
            bias_init=bias_init,
            name=name,
            backend=backend,
        )

    def _build_graph(self, bias: bool, backend: type[DeepLearningBackend[TensorType]]):
        graph = Graph()
        input_node = Identity(backend=backend)
        matmul_node = MatMul(backend=backend)
        matmul_node_2 = MatMul(backend=backend)
        add_node = Add(backend=backend)
        add_node_2 = Add(backend=backend)
        multiply_node = Multiply(backend=backend)

        with graph.tracker(1) as x:
            x = input_node(x)
            x_1 = matmul_node(x, self.weight())
            x_2 = matmul_node_2(x, self.weight_2())
            x_3 = multiply_node(x_1, x_2)
            x_4 = add_node(x_3, x_1)
            if bias:
                add_node_2(x_4, self.bias())

        if bias:
            output = add_node_2.output_ports[0]
        else:
            output = add_node.output_ports[0]

        return graph, input_node.input_ports[0], output
