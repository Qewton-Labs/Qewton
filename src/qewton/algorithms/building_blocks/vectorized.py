"""A node run over members at once: :class:`Vectorized`."""

from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from typing import Any

from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.backends import Backend
from qewton.backends.selection import backend_or_in_use
from qewton.config.axes import AxesDim, BatchAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.graphs.control_nodes.graph_node import GraphNode
from qewton.graphs.graphs import Graph
from qewton.graphs.node_properties import NodeProperty
from qewton.graphs.nodes import InputPort, Node, OutputPort
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.parameters.trainable_parameters import TrainableParameters


class Vectorized(GraphNode):
    """`node` run for several members at once (`backend.vmap`), e.g. an
    ensemble of models, or a solver for several coefficients.

    Each member computes what `node` computes with its own parameters and
    inputs. The inputs in `per_member` and every output carry the members
    along a leading axis (a `BatchAxes` of `members`); the other inputs are
    shared by all members. Inside, `node` sees the data of one member: its
    configurations are those of one member. Random nodes inside draw
    different numbers per member.

    Args:
        node: The node run per member; it must be `TRACEABLE` and not
            `STATEFUL`.
        members: The number of members.
        per_member: The input ports of `node` whose values carry the
            members; the others are shared.
        own_parameters: Whether each member has parameters of its own
            (stacked along a leading axis, member m drawn from the key of
            the parameter's path with m folded in) or all members share
            those of `node`.
        name: The name of the node.
        backend: The backend; the one of `node` by default.

    Raises:
        ValueError: If `node` is not `TRACEABLE` or is `STATEFUL`, or if
            nothing differs between the members.
    """

    def __init__(
        self,
        node: Node,
        members: int | HyperParameter,
        per_member: tuple[InputPort, ...] | list[InputPort] = (),
        own_parameters: bool = True,
        name: str = "vectorized",
        backend: type[Backend] | None = None,
    ) -> None:
        backend = backend_or_in_use(backend or node.backend)
        if NodeProperty.TRACEABLE not in node.properties or NodeProperty.STATEFUL in node.properties:
            raise ValueError(
                f"{node.name} can not run vectorized: it has to be traceable and without state."
            )
        if not per_member and not own_parameters:
            raise ValueError(f"Nothing of {node.name} differs between the members.")
        self.node = node
        self.members = HyperParameter.from_value(members, "Members")
        self.per_member = tuple(per_member)
        self.own_parameters = own_parameters

        graph = Graph()
        graph.add_node(node)
        inputs = {
            InputPort(data_configuration=self._declared(port, port in self.per_member), node=self, name=port.name):
                [port]
            for port in node.input_ports
        }
        outputs = {
            OutputPort(data_configuration=self._declared(port, True), node=self, name=port.name): port
            for port in node.output_ports
        }
        super().__init__(graph=graph, input_ports=inputs, output_ports=outputs, name=name, backend=backend)

    def _declared(self, port, of_members: bool) -> DataConfiguration:
        """The declaration of the port of this node for `port` of `node`:
        the member axis before the axes `port` declares, or those alone for
        a shared input."""
        inner = port.data_configuration
        members = (BatchAxes(AxesDim(self.members)),) if of_members else ()
        return DataConfiguration(*members, *inner.axes, dtype=inner.dtype, element_dtype=inner.element_dtype)

    @property
    def hyperparameters(self) -> list[HyperParameter]:
        return [self.members]

    @property
    def runs_inner_steps(self) -> bool:
        return False

    def seen_inside(self, port, config):
        """Inside, a port of the members lacks the member axis."""
        if port in self.output_ports or self._inner_port(port) in self.per_member:
            return config.drop(0)
        return config

    def _inner_port(self, port: InputPort) -> InputPort:
        return self.node.input_ports[self.input_ports.index(port)]

    def key_initial_values(self, graph, number: int, depth: int, draw: bool) -> None:
        """With `draw`, give the parameters inside their members' values
        now (see :meth:`_give_members_values`)."""
        if draw:
            self._give_members_values()

    def _give_members_values(self) -> None:
        """Give every parameter inside without values those of each member,
        stacked: member m draws `ParameterNode.initial_values(m)`."""
        if not self.own_parameters:
            return
        for parameter in self._parameters():
            if not parameter.has_values:
                values = self.backend.math.stack(
                    [parameter.initial_values(m) for m in range(self.members.value)]
                )
                parameter.set_trainable_parameter(
                    TrainableParameters(parameter, self.backend.param.initialize(values))
                )

    def member(self, m: int) -> Node:
        """A copy of `node` with the parameters of member `m`, a node of
        its own, e.g. the best member of an ensemble to keep."""
        node = deepcopy(self.node)
        if self.own_parameters:
            self._give_members_values()
            math = self.backend.math
            for parameter in self._parameters(node):
                value = math.copy(self.backend.grad.constant(parameter.trainable_parameters.parameters[m]))
                parameter.set_trainable_parameter(
                    TrainableParameters(parameter, self.backend.param.initialize(value))
                )
        return node

    def _parameters(self, node: Node | None = None) -> list[ParameterNode]:
        """The parameter nodes inside `node` (by default that of this node)."""
        node = self.node if node is None else node
        found = []

        def collect(graph: Graph) -> None:
            for inner in graph.sorted_nodes if graph.graph_was_sorted else graph.nodes:
                if isinstance(inner, ParameterNode):
                    found.append(inner)
                elif isinstance(inner, GraphNode):
                    collect(inner.inner_graph)

        if isinstance(node, ParameterNode):
            return [node]
        if isinstance(node, GraphNode):
            collect(node.inner_graph)
        return found

    def forward(self, *args: Any) -> Any:
        """The outputs of `node` for every member, the members along the
        leading axis."""
        return self.backend.outside_compilation(self._members)(*args)

    def _members(self, *args: Any) -> Any:
        # every parameter drawn before the members run, so none is drawn inside
        self._give_members_values()
        drawn = [parameter.forward() for parameter in self._parameters()]
        parameters, values = (self._parameters(), drawn) if self.own_parameters else ([], [])
        in_axes = (0,) * len(values) + tuple(
            0 if port in self.per_member else None for port in self.node.input_ports
        )
        places = []

        def member(*values_and_inputs):
            with ExitStack() as bound:
                for parameter, value in zip(parameters, values_and_inputs):
                    bound.enter_context(parameter.bound_to(value))
                outputs = GraphNode.forward(self, *values_and_inputs[len(values):])
            # the values inside, stacked like the outputs, for `value_of`
            inner = {
                place: value
                for place, value in self._graph.values.items()
                if place[1].node is not self and isinstance(value, self.backend.default_dtype)
            }
            places[:] = inner
            return outputs, tuple(inner.values())

        # keys per member only where something draws (a random node inside
        # runs in a context of keys of the run, see `NodeProperty.RANDOM`)
        vmap = self.backend.vmap if NodeProperty.RANDOM in self.properties else self.backend.math.vmap
        outputs, inner = vmap(member, in_axes)(*values, *args)
        self._graph.remember(
            {**{((), port): value for port, value in zip(self.input_ports, args)}, **dict(zip(places, inner))}
        )
        return outputs
