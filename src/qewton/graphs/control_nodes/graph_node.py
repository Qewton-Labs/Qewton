from __future__ import annotations
from typing import Callable
import inspect

from qewton.graphs.node_properties import NodeProperty
from qewton.graphs.nodes import InputPort, Node, NodeState, OutputPort, Port
from qewton.backends.selection import backend_or_in_use, use_backend
from qewton.graphs.graphs import Graph
from qewton.backends import Backend, BackendData, TensorType
from qewton.optim.base import EvaluationPhase
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.parameters.trainable_parameters import _TrainableParameterBase


class GraphNode(Node[TensorType]):
    """
    A node that encapsulates an entire graph.

    The inner graph is executed when the `run` method of this node is called.
    Input and output ports of the inner graph are mapped to the input and output
    ports of this `GraphNode`, allowing a complete graph to be used as a single
    node within a larger graph structure.

    Args:
        graph (Graph | None): The graph to be encapsulated by this node; None
            for a node that builds it later (in `build`, e.g. once sizes are
            inferred). Its `forward` then declares all ports.
        input_ports (list[InputPort] | dict[InputPort, list[InputPort]]):
            Defines how the input ports of this GraphNode map to the input ports of
            the inner graph.
            If a list, new input ports for this node are created, and inner graph
            inputs are mapped by order.
            If a dict, keys are this GraphNode's input ports, values are lists of
            corresponding inner graph input ports.
        output_ports (list[OutputPort] | dict[OutputPort, Port]):
            Defines how the output ports of this GraphNode map to the output ports of
            the inner graph.
            If a list, new output ports for this node are created, and inner graph
            outputs are mapped by order.
            If a dict, keys are this GraphNode's output ports, values are
            corresponding inner graph output ports.
        name (str, optional): The name of this node. Defaults to "GraphNode".
        backend (type[Backend[TensorType]], optional): The backend type for tensor
            operations. Defaults to Backend.

    Attributes:
        inner_graph (Graph): The encapsulated graph.
        convert (bool, optional): Whether the ports of this node may be of
            another backend than those of the inner graph they map to; values
            are then converted (see :meth:`~qewton.graphs.graphs.Graph.connect`).
            Defaults to False.
    """

    _convert: bool = False  # of nodes in files saved without it

    _graph: BackendData[Graph]

    def __init__(
        self,
        graph: Graph | None,
        input_ports: list[InputPort] | dict[InputPort, list[InputPort]],
        output_ports: list[OutputPort] | dict[OutputPort, Port],
        name: str = "GraphNode",
        backend: type[Backend[TensorType]] = Backend,
        convert: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(name=name, backend=backend, **kwargs)
        self._convert = convert

        if graph is None:
            self._without_inner_graph()
            return
        self._graph = graph

        self._input_ports = []

        self.configs_defined_in_forward = self._configs_were_defined_in_forward()
        in_forward_ports, out_forward_ports = self._build_ports(self.forward, self)
        for i, p in enumerate(input_ports):
            if isinstance(input_ports, dict):
                self._input_ports.append(p)
                for inner_port in input_ports[p]:
                    self._graph.connect_from_outside_of_graph(p, inner_port, convert=self._convert)
            else:
                if self.configs_defined_in_forward:
                    port_config = in_forward_ports[i].data_configuration
                else:
                    port_config = p.data_configuration
                self._input_ports.append(
                    InputPort(
                        data_configuration=port_config,
                        node=self,
                        name=p.name,
                    )
                )
                self._graph.connect_from_outside_of_graph(self._input_ports[-1], p, convert=self._convert)

        self._output_ports = []
        for i, p in enumerate(output_ports):
            if isinstance(output_ports, dict):
                self._output_ports.append(p)
                if output_ports[p].node == self:
                    self._graph.add_skip_connection(output_ports[p], p)
                else:
                    self._graph.connect_to_outside_of_graph(
                        output_ports[p], p, convert=self._convert  # type: ignore
                    )
            else:
                if self.configs_defined_in_forward:
                    port_config = out_forward_ports[i].data_configuration
                else:
                    port_config = p.data_configuration
                self._output_ports.append(
                    OutputPort(
                        data_configuration=port_config,
                        node=self,
                        name=p.name,
                    )
                )
                self._graph.connect_to_outside_of_graph(p, self._output_ports[-1], convert=self._convert)

    def upgrade(self, version: int) -> None:
        """See :meth:`Node.upgrade`; the inner nodes are upgraded first, and
        ports not declared in :meth:`forward` copy the configuration of the
        inner port they lead to.

        Args:
            version: The format version of the file.
        """
        if version >= 2:
            return
        for node in self._graph.nodes:
            node.upgrade(version)
        self.configs_defined_in_forward = self._configs_were_defined_in_forward()
        super().upgrade(version)
        if self.configs_defined_in_forward:
            return
        for edge in self._graph.edges_from_outside:
            if edge.from_port.node is self:
                edge.from_port.update_static_data_configuration(
                    edge.to_port.data_configuration
                )
        for edge in self._graph.edges_to_outside:
            if edge.to_port.node is self:
                edge.to_port.update_static_data_configuration(
                    edge.from_port.data_configuration
                )

    def _without_inner_graph(self) -> None:
        """Keep the ports its `forward` declares (see `Node`) with an empty
        inner graph, which `build` replaces."""
        if not self._configs_were_defined_in_forward():
            raise ValueError(
                f"{self.name} has no inner graph yet, so its forward has to declare "
                "all its ports."
            )
        self._graph = Graph()
        self.configs_defined_in_forward = True

    def update_inner_input_ports(
        self, new_input_ports: list[InputPort] | dict[InputPort, list[InputPort]]
    ):
        """
        Updates the connections for the inner graph's input ports.

        This method is typically used during graph setup establish how external inputs
        connect to the encapsulated graph.

        Args:
            new_input_ports (list[InputPort] | dict[InputPort, list[InputPort]]): The
                new input port configuration.
        """
        for i, p in enumerate(new_input_ports):
            if isinstance(new_input_ports, dict):
                for inner_port in new_input_ports[p]:
                    self._graph.connect_from_outside_of_graph(p, inner_port, convert=self._convert)
            else:
                self._graph.connect_from_outside_of_graph(self._input_ports[i], p, convert=self._convert)

    def update_inner_output_ports(
        self, new_output_ports: list[OutputPort] | dict[OutputPort, OutputPort]
    ):
        """
        Updates the connections for the inner graph's output ports.

        Similar to `update_inner_input_ports`, this method allows changing
        how the encapsulated graph's outputs are exposed as this GraphNode's outputs.

        Args:
            new_output_ports (list[OutputPort] | dict[OutputPort, OutputPort]): The new
                output port configuration.
        """
        for i, p in enumerate(new_output_ports):
            if isinstance(new_output_ports, dict):
                self._graph.connect_to_outside_of_graph(new_output_ports[p], p, convert=self._convert)
            else:
                self._graph.connect_to_outside_of_graph(p, self._output_ports[i], convert=self._convert)

    @property
    def inner_graph(self):
        return self._graph

    def seen_inside(self, port, config):
        """The configuration `config` of `port` of this node at its place as
        the inner graph sees it at the boundary: the same by default (a
        `Vectorized` node removes the member axis)."""
        return config

    @property
    def runs_inner_steps(self) -> bool:
        """Whether a graph containing this node runs the steps of the inner
        graph in its place (True), or this node as one step."""
        return True

    @property
    def properties(self) -> frozenset[NodeProperty]:
        """The properties the inner nodes give this node (see
        :meth:`NodeProperty.of_container`)."""
        inner = [] if self._graph is None else self._graph.nodes
        return frozenset(prop for prop in NodeProperty if prop.of_container(node.properties for node in inner))

    def properties_in(self, mode: EvaluationPhase) -> frozenset[NodeProperty]:
        """The properties the inner nodes give this node in `mode` (see
        :meth:`NodeProperty.of_container`)."""
        inner = [] if self._graph is None else self._graph.nodes
        return frozenset(
            prop for prop in NodeProperty if prop.of_container(node.properties_in(mode) for node in inner)
        )

    @property
    def hyperparameters(self) -> list[HyperParameter]:
        """
        Collects and returns all hyperparameters from the nodes within the encapsulated
        graph.

        Returns:
            list[HyperParameter]: A list of all hyperparameters found in the inner graph.
        """
        hp_list = []
        for node in self._graph.nodes:
            hp_list.extend(node.hyperparameters)
        return hp_list

    @property
    def state_nodes(self) -> list:
        """The StateNodes of the inner graph, at any depth."""
        found = []
        for node in self._graph.nodes:
            found.extend(n for n in node.state_nodes if n not in found)
        return found

    @property
    def trainable_parameters(self) -> _TrainableParameterBase:
        """
        Collects and returns all trainable parameters from the nodes within the
        encapsulated graph.

        Returns:
            _TrainableParameterBase: A collection of trainable parameters from the inner
                graph.
        """
        return self._graph.collect_trainable_parameters()

    @property
    def _trainable_parameters(self) -> _TrainableParameterBase:
        """
        Internal method to return trainable parameters, delegating to the graph's
        collection method.

        Returns:
            _TrainableParameterBase: A collection of trainable parameters.
        """
        return self.trainable_parameters

    def forward(self, *args, **kwargs):
        """Evaluate the inner graph on the inputs.

        Subclasses override this method only to declare the data
        configurations of their ports with ``typing.Annotated``; the body
        stays ``return super().forward(...)``. Inside a graph, the steps of
        the inner graph run in place of this node instead (see
        :attr:`runs_inner_steps`).

        Args:
            *args: The values of the input ports, in order.
            **kwargs: The values of input ports by name.

        Returns:
            Any: The value of the output port, or a tuple for several.

        Raises:
            RuntimeError: If the node is not built and waits for sizes to be
                inferred from connected data.
        """
        if self.state == NodeState.UNINITIALIZED:
            self.require_known_sizes()
        inputs = dict(zip(self.input_ports, args))
        inputs.update({self.get_input_port(key): value for key, value in kwargs.items()})
        outputs = self._graph.evaluate(inputs, self.output_ports, self.mode, self.step)
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)

    def setup_graph(
        self,
        graph: Graph,
        input_ports: list[InputPort] | dict[InputPort, list[InputPort]],
        output_ports: list[OutputPort] | dict[OutputPort, OutputPort],
    ):
        """
        Sets up the encapsulated graph and its port mappings.

        This method is intended to be called during the `setup` phase of the node,
        not during initialization, to allow for dynamic graph construction. The
        nodes of `graph` are placed like this node before they
        are set up, so what they make (e.g. drawn parameters) is made there.

        Args:
            graph (Graph): The graph to encapsulate.
            input_ports (list[InputPort] | dict[InputPort, list[InputPort]]): Input port
                mapping.
            output_ports (list[OutputPort] | dict[OutputPort, OutputPort]): Output port
                mapping.
        """
        self._graph = graph
        if self.placement is not None:
            for node in graph.nodes:
                node.to(self.placement)
        self.update_inner_input_ports(input_ports)
        self.update_inner_output_ports(output_ports)
        self._graph.setup(plan=False)

    def _configs_were_defined_in_forward(self):
        """
        Checks if the data configurations for the GraphNode's ports were explicitly
        defined using `Annotated` type hints in its `forward` method.

        Returns:
            bool: True if configurations were defined in `forward`, False otherwise.
        """
        call_sig = inspect.signature(self.forward)
        for param in call_sig.parameters.values():
            hint = param.annotation
            _, was_annotated = self._unwrap_annotated(hint, self)
            if not was_annotated:
                return False
        return True

    _setup_of_library = True

    def setup(self, graph=None) -> None:
        """Build this node (see :meth:`Node.setup`), then set up its inner
        graph.

        Args:
            graph (Graph, optional): The graph being set up.
        """
        super().setup(graph)
        self._graph.setup(plan=False)

    def set_mode(self, new_mode: EvaluationPhase):
        self._graph.mode = new_mode
        for node in self._graph.nodes:
            node.set_mode(new_mode)
        return super().set_mode(new_mode)

    def set_step(self, step: int | None):
        for node in self._graph.nodes:
            node.set_step(step)
        return super().set_step(step)

    def reset(self):
        """Make this node and every node of its inner graph unbuilt (see
        :meth:`Node.reset`)."""
        for node in self._graph.nodes:
            node.reset()
        super().reset()

    def fix_node_state(self) -> None:
        """Fix every node of the inner graph as well (see
        :meth:`Node.fix_node_state`), so that none of its parameters is
        trained. Values that runs change (a StateNode, e.g. the running
        statistics of a batch normalization) still change."""
        super().fix_node_state()
        if self.state == NodeState.FIXED:
            for node in self._graph.nodes:
                node.fix_node_state()

    def unfreeze(self):
        """Unfreezes the node, allowing modifications. (Currently a placeholder)."""
        # for zooming into the graph and modifying stuff

    def _build_graph_from_function(self, function, backend):
        with use_backend(backend):
            graph, input_ports, output_ports = Graph.from_function(function, self._convert)
        outer_input_ports, outer_output_ports = Node._build_ports(function, self)

        # Outputs that are integers are automatically mapped to the
        # corresponding input ports.
        output_ports_remapped = []
        for i, port in enumerate(output_ports):
            if isinstance(port, int):
                output_ports_remapped.append(outer_input_ports[i])
            else:
                output_ports_remapped.append(port)
        output_ports = output_ports_remapped

        # If signature does not include any information about the output,
        # derive them from the return values
        if len(outer_output_ports) == 0:
            for p in output_ports:
                outer_output_ports.append(
                    OutputPort(
                        p.data_configuration,
                        self,  # type: ignore
                        name=p.name,
                    )
                )
        # Make input ports consistent
        input_port_list = []
        for p in input_ports:
            if not isinstance(p, list):
                input_port_list.append([p])
            else:
                input_port_list.append(p)

        # Build graph node:
        input_ports_dict = dict(zip(outer_input_ports, input_port_list))
        output_ports_dict = dict(zip(outer_output_ports, output_ports))
        return graph, input_ports_dict, output_ports_dict

    @property
    def memory_consumption(self) -> int:
        """The bytes of its own data and of the nodes of its inner graph."""
        return super().memory_consumption + sum(node.memory_consumption for node in self._graph.nodes)


class FusedGraphNode(GraphNode):
    """A GraphNode with a fused implementation that computes the same as its
    inner graph, e.g. an affine map as one matrix product with bias
    (`addmm`) instead of a product and a sum.

    The inner graph is the node's decomposition: it is matched, shown and
    saved like that of every GraphNode. Runs use the fused implementation
    (:meth:`fused_forward`), as one step inside a graph; with `fused` set to
    False they run the inner graph, e.g. to look at its intermediate values.
    Each subclass is tested to compute the same both ways.

    Attributes:
        fused (bool): Whether runs use the fused implementation. Defaults to
            True. A graph containing the node follows a change once it plans
            anew (:meth:`Graph.setup`); until then it computes the same values
            the other way.
    """

    fused: bool = True

    @property
    def runs_inner_steps(self) -> bool:
        return not self.fused

    def forward(self, *args, **kwargs):
        """The fused implementation if `fused`, else the inner graph (see
        :meth:`GraphNode.forward`)."""
        if self.fused:
            self._graph.remember({})  # no values inside
            return self.fused_forward(*args, **kwargs)
        return super().forward(*args, **kwargs)

    def fused_forward(self, *args, **kwargs):
        """The outputs computed at once from the inputs, equal to those of
        the inner graph.

        Raises:
            NotImplementedError: Always; subclasses implement it.
        """
        raise NotImplementedError(f"{type(self).__name__} declares no fused implementation.")


class FromFunctionNode(GraphNode):
    """
    A GraphNode that is constructed by analyzing the signature and execution
    flow of a provided function.

    This node automatically builds an internal graph based on how `TrackingObject`s
    are used within the given function.

    Args:
        function (Callable): The function to analyze for building the graph.
        name (str, optional): The name of this node. Defaults to "FromFunctionNode".
        backend (type[Backend[TensorType]], optional): The backend of this node
            and of every node created while `function` is traced. Defaults to
            the backend in use.
        convert (bool, optional): Whether `function` may call nodes of other
            backends, e.g. a solver in NumPy; values are then converted (see
            :meth:`~qewton.graphs.graphs.Graph.connect`). Defaults to False.
    """

    def __init__(
        self,
        function: Callable,
        name="FromFunctionNode",
        backend: type[Backend[TensorType]] | None = None,
        convert: bool = False,
    ) -> None:
        backend = backend_or_in_use(backend)
        self._convert = convert
        graph, input_ports_dict, output_ports_dict = self._build_graph_from_function(
            function, backend=backend
        )
        super().__init__(
            graph, input_ports_dict, output_ports_dict, name=name, backend=backend, convert=convert
        )
        self._graph.setup(plan=False)


class TrackedNode(FromFunctionNode):
    """
    A GraphNode where the internal graph is automatically built by tracking the
    `forward` method's execution.

    Args:
        name (str, optional): The name of this node. Defaults to "TrackedNode".
        backend (type[Backend[TensorType]], optional): The backend of this node
            and of every node created while `forward` is traced. Defaults to
            the backend in use.
        convert (bool, optional): Whether `forward` may call nodes of other
            backends (see :class:`FromFunctionNode`). Defaults to False.
    """

    def __init__(self, name="TrackedNode", backend: type[Backend[TensorType]] | None = None,
                 convert: bool = False):
        backend = backend_or_in_use(backend)
        super().__init__(self.forward, name=name, backend=backend, convert=convert)

    def unfreeze(self):
        """
        Unfreezes the node. For a TrackedNode, this currently does nothing,
        but could be extended to convert it into a modifiable GraphNode.
        """
        # todo, this makes this a normal GraphNode and unfreezes it?

    def build(self) -> None:
        new_graph, input_ports_dict, output_ports_dict = self._build_graph_from_function(
            self.forward, backend=self.backend
        )
        # Tracking builds new outer ports; the inner graph is connected to the
        # ports this node already has, in the same order.
        input_ports_dict = dict(zip(self.input_ports, input_ports_dict.values()))
        output_ports_dict = dict(zip(self.output_ports, output_ports_dict.values()))
        self.setup_graph(
            new_graph,
            input_ports=input_ports_dict,
            output_ports=output_ports_dict,
        )

class CopiedNode(GraphNode):
    """
    A special type of GraphNode that encapsulates a copy of another Node.

    This allows for creating instances of existing nodes within a single graph context
    without directly modifying the original node.

    Args:
        node_to_copy (Node): The node to be copied and encapsulated.
    """

    def __init__(self, node_to_copy: Node) -> None:
        self.copied_node = node_to_copy
        super().__init__(
            Graph(), self.copied_node.input_ports, self.copied_node.output_ports
        )
        self.forward = self.copied_node.forward

    def copy(self):
        """
        Returns a new CopiedNode instance that refers to the same original node.

        This prevents infinite recursion if `copy` is called on an already copied node.
        """
        return CopiedNode(self.copied_node)
