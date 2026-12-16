from qewton.backends import ComputingBackend, TensorType
from qewton.config.axes import AxesDim, FeatureAxes
from qewton.config.variables import Variable
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.graphs.graphs import Graph
from qewton.graphs.nodes import Node
from qewton.graphs.control_nodes.graph_node import GraphNode


class DeepONet(GraphNode[TensorType]):
    """A general deep operator network (DeepONet) architecture that consists
    of a branch network, a trunk network, and a merge node.
    Internally this will create a graph that connects the branch and trunk
    networks to the merge node. The branch and trunk net should both only
    have one input and one output port. The merge node should have two input
    ports and one output port.
    The first input port of the DeepONet will be connected to the branch network,
    and the second input port of the DeepONet to the trunk network.

    Args:
        branch_net (Node[TensorType]): The branch network of the DeepONet.
            Should have one input and one output port. It handles the
            "parameters" of the operator.
        trunk_net (Node[TensorType]): The trunk network of the DeepONet.
            Should have one input and one output port. It handles the
            "coordinates" of the operator.
        merge_node (Node[TensorType]): The merge node of the DeepONet.
            Should have two input ports and one output port. It handles
            the connection/merging of the branch and trunk networks.
        name (str, optional): Defaults to "DeepONet".
        backend (type[ComputingBackend[TensorType]], optional):
            Defaults to the backend of the branch network.
    """

    def __init__(
        self,
        branch_net: Node[TensorType],
        trunk_net: Node[TensorType],
        merge_node: Node[TensorType],
        name="DeepONet",
        backend: type[ComputingBackend[TensorType]] | None = None,
        **kwargs,
    ):
        if backend is None:
            backend = branch_net.backend
        self._check_nodes(branch_net, trunk_net, merge_node, backend)

        self.branch_net = branch_net
        self.trunk_net = trunk_net
        self.merge_node = merge_node

        graph = Graph()
        graph.connect(self.branch_net, self.merge_node.input_ports[0])
        graph.connect(self.trunk_net, self.merge_node.input_ports[1])
        super().__init__(
            graph=graph,
            name=name,
            input_ports=self.branch_net.input_ports + self.trunk_net.input_ports,
            output_ports=self.merge_node.output_ports,
            backend=backend,
            **kwargs,
        )
        # Only the inner graph: a subclass that starts unbuilt is built by
        # its own setup, once what it infers from its inputs is known.
        if not self.open_hyperparameters:
            self._graph.setup(plan=False)

    def _check_nodes(self, branch_net, trunk_net, merge_node, backend):
        assert (
            branch_net.backend == backend
        ), "Branch network backend must match DeepONet backend."
        assert (
            trunk_net.backend == backend
        ), "Trunk network backend must match DeepONet backend."
        assert (
            merge_node.backend == backend
        ), "Merge node backend must match DeepONet backend."
        assert (
            len(merge_node.input_ports) == 2
        ), "Merge node must have exactly two input ports."
        assert (
            len(branch_net.output_ports) == 1
        ), "Branch network must have exactly one output port."
        assert (
            len(trunk_net.output_ports) == 1
        ), "Trunk network must have exactly one output port."

    def upgrade(self, version: int) -> None:
        """See :meth:`~qewton.graphs.control_nodes.graph_node.GraphNode.upgrade`.

        Args:
            version: The format version of the file.

        Raises:
            ValueError: For a file of version 1, whose DeepONets merge branch
                and trunk differently.
        """
        if version < 2:
            raise ValueError(
                f"{type(self).__name__} saved in file format version {version} can not "
                "be loaded: DeepONets now merge branch and trunk differently. Build "
                "the model again and train it."
            )
        super().upgrade(version)

    @property
    def hyperparameters(self) -> list:
        return (
            self.branch_net.hyperparameters
            + self.trunk_net.hyperparameters
            + self.merge_node.hyperparameters
        )


def feature_axes(size: int | Variable | HyperParameter) -> FeatureAxes:
    """The feature axes of an input or output of a DeepONet: of the Variable,
    or of the size, bound to it if it is a HyperParameter."""
    if isinstance(size, Variable):
        return FeatureAxes(size)
    return FeatureAxes(shape=(AxesDim(HyperParameter.from_value(size, "Feature size")),))
