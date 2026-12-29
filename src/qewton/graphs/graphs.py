"""Computation graphs (DAGs) of nodes and the tracking objects that build
them from plain Python functions."""

from __future__ import annotations
from collections import deque
from contextlib import contextmanager, ExitStack, nullcontext
from typing import Any, Callable, Iterable, TYPE_CHECKING
from warnings import warn
import inspect
import zlib
import numpy as np

from qewton.config.axes import FeatureAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.matching import Matching
from qewton.config.devices import DataParallel, Device, device_named
from qewton.config.errors import DataConfigMismatchError, StructureUnknown
from qewton.config.variables import Variable
from qewton.config.saving.saving import Serializable, Transient
from qewton.graphs.nodes import (
    InputPort,
    Node,
    EvaluationPhase,
    NodeState,
    OutputPort,
    Port,
)
from qewton.graphs.control_nodes.data_processing_node import DataProcessingNode
from qewton.optim.parameters.trainable_parameters import TrainableParametersCollection
from qewton.graphs.edges import Edge
from qewton.graphs.node_set import NodeSet
from qewton.backends.selection import backend_of, registered_backends
from qewton.backends.base import Backend
from qewton.backends.moving import moves, moving, placings
from qewton.graphs.plan import Plan, Step, plan_steps, run_key_place, value_at
from qewton.graphs.transfers import Transfer
from qewton.graphs.splits import Splits
from qewton.backends.parallel import agreed, check_ranks, gathered

if TYPE_CHECKING:
    # qewton.visualization and qewton.data.dataloaders.sampler.point_sampler
    # transitively import this module, so they are only imported for type
    # checking here and locally inside the methods that need them.
    from qewton.visualization.plots.base import Plot
    from qewton.visualization.plots.graph import GraphPlot
    from qewton.visualization.axes import ControlAxis, Selector
    from qewton.visualization.layout import Layout
    from qewton.visualization.scales import ColorScale


class Graph(Serializable):
    """Directed acyclic graph (DAG) of interconnected nodes.

    Nodes are connected port to port via :class:`~qewton.graphs.edges.Edge`
    objects. Every connection merges the data configurations of both ports
    (see :meth:`~qewton.config.data_configurations.DataConfiguration.merge`):
    axes and dims that correspond become one object. A graph keeps the
    matched configuration and the value of every port it contains, also of
    the ports inside its GraphNodes, per *place*: a port together with the
    path of GraphNodes leading to it, so one node may occur at several places
    (see :meth:`config_of` and :meth:`value_of`). The static configurations
    of the ports stay untouched.

    Attributes:
        nodes (set[Node]): All nodes of this graph.
        sorted_nodes (list[Node]): The nodes in execution order, filled by
            :meth:`sort`.
        sorted_incoming_edges (list[dict[Port, Edge]]): For each entry of
            `sorted_nodes`, its incoming edges keyed by the input port they end
            in.
        graph_was_sorted (bool): Whether :meth:`sort` was called since the last
            structural change.
        mode (EvaluationPhase): The evaluation phase of this graph.
        incoming_edges (dict[Node, list[Edge]]): Incoming edges of each node,
            including edges from outside of the graph.
        outgoing_edges (dict[Node, list[Edge]]): Outgoing edges of each node,
            including edges to outside of the graph.
        skip_connections (list[Edge]): Edges added by
            :meth:`add_skip_connection`.
        edges_from_outside (list[Edge]): Edges from a port outside of this
            graph into one of its nodes.
        edges_to_outside (list[Edge]): Edges from one of its nodes to a port
            outside of this graph.
    """

    def __init__(self):
        self.nodes = NodeSet()
        self.sorted_nodes: list[Node] = []
        self.graph_was_sorted = False
        self.mode = EvaluationPhase.PREDICT
        # The mesh distance of the last run, None if it sampled as usual;
        # visualize(run=False) reads the configurations in that mode.
        self._discretization = None

        self.incoming_edges: dict[Node, list[Edge]] = {}
        self.outgoing_edges: dict[Node, list[Edge]] = {}
        self.skip_connections: list[Edge] = []

        self.sorted_incoming_edges: list[dict[Port, Edge]] = []

        self.edges_from_outside: list[Edge] = []
        self.edges_to_outside: list[Edge] = []

        # The matching of the configurations, with one place per node at a path
        # of GraphNodes, (path, node). The places whose `relate` waits for more
        # structure. Per place of a port, (path, port): its value in the last
        # run. The plan of the evaluation steps; None until planned.
        self._matching = Matching()
        self._waiting: list[tuple] = []
        self._values: dict[tuple, Any] = {}
        self._plan: Plan | None = None
        # The GraphNodes whose inner steps the plan runs in their place.
        self._inner_runs: frozenset = frozenset()
        # The places the last run was asked to keep; None if it kept all.
        self._kept: frozenset | None = None
        self._compiled = False
        # The keys of runs (`seed`): the seed of their first key, None until
        # drawn; per phase, the step of its next run.
        self._seed: int | None = None
        self._runs: dict[EvaluationPhase, int] = {}
        # The number of moves between backends when the matching was made
        # (see `_follow_moves`).
        self._moves = moves()
        # The steps before planning, the placements of their nodes when
        # planned, and the number of nodes placed until then (see
        # `_follow_placings`).
        self._steps: list[Step] = []
        self._placements: tuple = ()
        self._placings = placings()
        # Which of their nodes were fixed then (see `_follow_fixing`).
        self._fixed: tuple = ()

    # What a run leaves behind, rebuilt from the structure when needed.
    mode = Transient(EvaluationPhase.PREDICT)
    _discretization = Transient(None)
    _matching = Transient(factory=Matching)
    _waiting = Transient(factory=list)
    _values = Transient(factory=dict)
    _plan = Transient(None)
    _inner_runs = Transient(frozenset())
    _kept = Transient(None)
    _compiled = Transient(False)
    #: What the last run divided across the ranks (None on one rank).
    _run_splits = Transient(None)
    #: What a run in each phase divides across the ranks (`splits_in`).
    _splits = Transient(factory=dict)
    #: The moves to another backend it has followed (`_follow_moves`).
    _moves = Transient(factory=moves)
    _steps = Transient(factory=list)
    _placements = Transient(())
    _placings = Transient(factory=placings)
    _fixed = Transient(())

    def load(self, serializer, data_config: dict) -> None:
        super().load(serializer, data_config)
        # files saved before keys of runs
        self.__dict__.setdefault("_seed", None)
        self.__dict__.setdefault("_runs", {})

    def upgrade(self, version: int) -> None:
        """Files of version 3 and before hold the nodes in a `set`.

        Args:
            version: The format version of the file.
        """
        if version < 4:
            self.nodes = NodeSet(self.nodes)

    def seed(self, seed: int | None) -> None:
        """Make the random nodes of the following runs draw from keys of
        `seed`: the run of step n in a phase gives each random node a key
        from `seed`, the phase, n and the node's place in the graph
        (`NodeProperty.RANDOM`). Runs of the same step draw the same
        numbers, as does a replay for a derivative; a node draws the same
        numbers whatever other random nodes there are. Without a seed, it
        is drawn from the backend's global generator at the first run
        (`set_seed` determines it). Seed and steps are saved with the
        graph; the steps start again at 0. Parameters not drawn yet draw
        their initial values from `seed` too (`ParameterNode`); seed a graph
        before setting it up.

        Args:
            seed: The seed; None draws one at the next run.
        """
        self._seed = seed
        self._runs = {}
        if self._plan is not None:
            self._key_initial_values()

    def _step_of(self, mode: EvaluationPhase, step: int | None) -> int:
        """`step`, or the step after the last run of `mode`; the next run
        of `mode` follows it."""
        if step is None:
            step = self._runs.get(mode, 0)
        self._runs[mode] = step + 1
        return step

    def _keys_of(self, plan: Plan, mode: EvaluationPhase, step: int) -> dict:
        """The key of the run of `step` in `mode` for each backend of a
        random step of `plan`, by place."""
        return {run_key_place(backend): self.run_key(backend, mode, step) for backend in plan.random_backends}

    def run_key(self, backend: type, mode: EvaluationPhase, step: Any) -> Any:
        """The key of the run of `step` in `mode` for the random nodes of
        `backend` (see :meth:`seed`); `step` may be a number or a value of
        the backend (e.g. inside a compiled step, see `random.fold_data`)."""
        random = backend.random
        return random.fold_in(random.fold_in(random.key(self.run_seed(backend)), mode.value), step)

    def run_seed(self, backend: type) -> int:
        """The seed of the run keys (:meth:`seed`); without one, drawn from
        `backend`'s global generator, on the host, so before a compiled
        step derives keys from it."""
        if self._seed is None:
            self._seed = backend.random.seed()
        return self._seed

    def run_keys(self, plan: Plan, mode: EvaluationPhase, step: int | None = None) -> dict:
        """The keys a run of `plan` (steps of this graph) draws from as
        step `step` of `mode` (None: the step after the last run), by
        place (see :meth:`seed`); the run is counted, so the next one
        follows it."""
        return self._keys_of(plan, mode, self._step_of(mode, step))

    @property
    def values(self) -> dict:
        """The values of the last run, by place (see :meth:`remember`)."""
        return self._values

    def remember(self, values: dict, splits: Splits | None = None) -> None:
        """Keep `values` (by place) as those of the last run, e.g. of a run
        whose steps ran elsewhere, which divided `splits` across the ranks;
        :meth:`value_of` gives None for the others and for values of a
        function being traced (`ComputingBackend.is_traced`), which are not
        kept."""
        self._values = {place: value for place, value in values.items() if not _is_traced(value)}
        self._kept, self._compiled, self._run_splits = None, False, splits

    def _invalidate(self) -> None:
        self._plan = None

    def _follow_moves(self) -> None:
        """Match again if nodes moved to another backend since the last
        matching (`Node.to`, counted by `moves`): their ports
        resolve to the new backend, and what was planned, compiled or
        computed before belongs to the old one."""
        if self._moves == moves():
            return
        self._plan, self._values, self._kept, self._compiled = None, {}, None, False
        self._rematch()
        self._moves = moves()

    def _follow_placings(self) -> None:
        """Plan the steps again if nodes of them were placed elsewhere since
        (`Node.to`, counted by `placings`): the transfers between their
        devices are part of the plan. The matching stays valid."""
        if self._plan is None or self._placings == placings():
            return
        if self._placements != tuple(step.node.placement for step in self._steps):
            self._plan_steps()
        self._placings = placings()

    def _follow_fixing(self) -> None:
        """Plan the steps again if nodes of them were fixed since
        (:meth:`Node.fix_node_state`): a fixed node may compute in another
        way (batch normalization), which compiled functions do not see."""
        if self._plan is not None and self._fixed != self._fixed_now():
            self._plan_steps()

    def _fixed_now(self) -> tuple[bool, ...]:
        return tuple(step.node.state is NodeState.FIXED for step in self._steps)

    def _backends_held(self) -> set:
        """The concrete backends of the nodes of this graph, inside
        GraphNodes too."""
        from qewton.graphs.control_nodes.graph_node import GraphNode

        held = set()
        for node in self.nodes:
            if node.backend is not Backend:
                held.add(node.backend)
            if isinstance(node, GraphNode):
                held |= node.inner_graph._backends_held()
        return held

    # region: Places

    def _structure(self, path: tuple) -> Graph:
        """The graph whose nodes are at `path`: this graph, or the inner
        graph of the last GraphNode of `path`."""
        return path[-1].inner_graph if path else self

    def _paths_to(self, node: Node, path: tuple = ()) -> list[tuple]:
        """All paths of GraphNodes leading to `node` in this graph."""
        from qewton.graphs.control_nodes.graph_node import GraphNode

        structure = self._structure(path)
        found = [path] if node in structure.nodes else []
        for inner in structure.nodes:
            if isinstance(inner, GraphNode):
                found += self._paths_to(node, path + (inner,))
        return found

    def _path_of(self, node: Node, within) -> tuple:
        """The path leading to `node`: `within`, or the only one there is."""
        if within is not None:
            return tuple(within)
        if node in self.nodes or self._matching.has_place(((), node)):
            return ()
        paths = self._paths_to(node)
        if len(paths) == 1:
            return paths[0]
        if not paths:
            raise ValueError(f"{node.name} is not part of this graph.")
        options = ", ".join("(" + ", ".join(n.name for n in p) + ")" for p in paths)
        raise ValueError(
            f"{node.name} occurs at several places of this graph; pass `within` "
            f"with the GraphNodes leading to one of them: {options}."
        )

    def _source(self, path: tuple, port: Port) -> tuple:
        """The place whose value the port at (path, port) carries: following
        incoming edges and the boundaries of GraphNodes, to the output that
        computes it, or to an unconnected input (its default)."""
        from qewton.graphs.control_nodes.graph_node import GraphNode

        structure = self._structure(path)
        node = port.node
        if isinstance(port, InputPort):
            for edge in structure.incoming_edges.get(node, []):
                if edge.to_port is port:
                    return self._source(path, edge.from_port)
            if path and node is path[-1]:
                return self._source(path[:-1], port)
            return (path, port)
        if node in structure.nodes and isinstance(node, GraphNode) and self._runs_inner_steps(node):
            return self._source(path + (node,), port)
        for edge in structure.edges_to_outside + structure.skip_connections:
            if edge.to_port is port:
                return self._source(path, edge.from_port)
        return (path, port)

    def _runs_inner_steps(self, node) -> bool:
        """Whether the steps of the inner graph of the GraphNode `node` run in
        its place: as planned (a change, e.g. of `FusedGraphNode.fused`,
        takes effect when the graph plans anew), as the node says while
        planning."""
        if self._plan is None:
            return node.runs_inner_steps
        return node in self._inner_runs

    def config_of(self, port: Port, within=None) -> DataConfiguration | None:
        """The matched data configuration of `port` in this graph.

        Args:
            port: A port of a node in this graph or in the inner graph of
                one of its GraphNodes, at any depth.
            within (tuple[GraphNode, ...], optional): The GraphNodes, from
                the outside in, leading to the node of `port`; needed only if
                the node occurs at several places of this graph.

        Returns:
            DataConfiguration or None: The configuration, or None if the node
                is not part of this graph.
        """
        try:
            path = self._path_of(port.node, within)
        except ValueError as error:
            if "several places" in str(error):
                raise
            return None
        self._follow_moves()
        if not self._matching.has_place((path, port.node)):
            self._ensure_plan()
        return self._matched_config(path, port)

    def _matched_config(self, path: tuple, port: Port) -> DataConfiguration | None:
        """The configuration of `port` at `path` as matched so far, without
        planning: None if its node has no place (e.g. inside a GraphNode not
        set up)."""
        if not self._matching.has_place((path, port.node)):
            return None
        return self._config(path, port).resolve()

    def value_of(self, port: Port, within=None) -> Any:
        """The value of `port` in the last run of this graph.

        Args:
            port: A port of a node in this graph or in the inner graph of
                one of its GraphNodes, at any depth.
            within (tuple[GraphNode, ...], optional): The GraphNodes, from
                the outside in, leading to the node of `port`; needed only if
                the node occurs at several places of this graph, e.g. a node
                whose weights are shared by two copies (:meth:`Node.copy`).

        After a run over several ranks (see :meth:`to`), a value holding a
        rank's part of the samples is gathered from every rank, whole, on
        every rank: every rank asks for it (a collective, through the host).

        Returns:
            Any: The value; None if it was not computed in the last run.

        Raises:
            ValueError: If the node of `port` is not part of this graph, or
                occurs at several places and `within` is not given; if the
                last run was compiled and did not keep the value, or ran the
                node inside a GraphNode whose inner graph runs on its own
                (e.g. `Vectorized`), whose values only an uncompiled run
                keeps.
        """
        place = self.place_of(port, within)
        for index, node in enumerate(place[0]):
            if not self._runs_inner_steps(node):
                # its inner graph ran on its own, inside the step of the node
                if self._compiled:
                    raise ValueError(
                        f"The value of {port.name} of {port.node.name} inside {node.name} is not "
                        "kept by a compiled run; run without compiling."
                    )
                return node.inner_graph.value_of(port, place[0][index + 1:])
        if place not in self._values and self._kept is not None:
            if place in self._plan.unkept(self._kept):
                raise ValueError(
                    f"The value of {port.name} of {port.node.name} was not kept by the last "
                    "compiled run; pass the port in `keep` of `run`, or run without compiling."
                )
        value = value_at(self._values, place)
        splits = self._run_splits
        if splits is None or value is None:
            return value
        path, source = place
        axis = splits.axis_of((path, source.node), source)
        if axis is None:
            return value
        backend = source.node.backend
        parts = gathered(backend, backend.to_numpy(value))  # of unequal sizes: through the host
        return backend.build_tensor(np.concatenate(parts, axis=axis), backend.dtype_of(value), backend.device_of(value))

    def place_of(self, port: Port, within=None) -> tuple:
        """The place whose value `port` has (see :meth:`value_of`): `(path, port)` of
        the output that computes it."""
        return self._source(self._path_of(port.node, within), port)

    # endregion
    # region: Matching

    def _instantiate(self, path: tuple, node: Node, inside: bool = True) -> None:
        """Give `node` its configurations at `path`: its declared ones as a
        place of the matching, matched inside a built GraphNode with its
        inner graph, related by its `relate`. With `inside` False, only the
        place (a node outside of this graph that an edge leads to)."""
        from qewton.graphs.control_nodes.graph_node import GraphNode

        if self._matching.has_place((path, node)):
            return
        self._place(path, node, node.input_ports + node.output_ports)
        if not inside:
            return
        # The inner graph of an unbuilt GraphNode is not valid yet; until its
        # setup builds it, only its declared ports count.
        if isinstance(node, GraphNode) and node.state != NodeState.UNINITIALIZED:
            inner_path = path + (node,)
            for inner in node.inner_graph.nodes:
                self._instantiate(inner_path, inner)
            for edge in node.inner_graph.all_edges():
                self._merge_edge(inner_path, edge)
        self._relate(path, node, refine=False)

    def _config(self, path: tuple, port: Port) -> DataConfiguration:
        """The configuration of `port` at `path`; a port of the GraphNode
        whose inner graph is at `path` (also this graph run on its own) is
        the one of its own place as seen inside (`GraphNode.seen_inside`)."""
        from qewton.graphs.control_nodes.graph_node import GraphNode

        node = port.node
        if path and node is path[-1]:
            return node.seen_inside(port, self._config(path[:-1], port))
        if not self._matching.has_place((path, node)):
            self._instantiate(path, node, inside=False)
        config = self._place(path, node, [port])[port]
        if not path and isinstance(node, GraphNode) and node not in self.nodes and node.inner_graph is self:
            return node.seen_inside(port, config)
        return config

    def _place(self, path: tuple, node: Node, ports: list[Port]) -> dict:
        """The configurations of `node` at `path`, with `ports` instantiated
        from their declarations; the dtype of each is resolved by the node's
        backend (:meth:`Node.get_dtype`)."""
        key = (path, node)
        known = self._matching.configs(key) if self._matching.has_place(key) else {}
        new = [port for port in ports if port not in known]
        configs = self._matching.place(key, {p: p.data_configuration for p in new})
        for port in new:
            configs[port].set_dtype(node.get_dtype(port.data_configuration.dtype, node.backend))
        return configs

    def _merge_edge(self, path: tuple, edge: Edge) -> None:
        """Merge the configurations of both ends of `edge` at `path`."""
        try:
            self._config(path, edge.from_port).merge(self._config(path, edge.to_port), edge.convert)
        except DataConfigMismatchError as error:
            raise DataConfigMismatchError(
                f"Connection of {edge.from_port.node.name} to "
                f"{edge.to_port.node.name} failed: {error}{self._conversion_hint(path, edge)}"
            ) from error

    def _conversion_hint(self, path: tuple, edge: Edge) -> str:
        """How to connect the ends of `edge` if they are of two backends."""
        dtypes = {self._config(path, port).dtype for port in (edge.from_port, edge.to_port)}
        if edge.convert or len(dtypes & {backend.default_dtype for backend in registered_backends()}) < 2:
            return ""
        return (
            " They compute in two backends: move one of them (`Node.to`), or let the value be converted in "
            "every run with `connect(..., convert=True)` or `Graph.tracker(convert=True)`."
        )

    def _relate(self, path: tuple, node: Node, refine: bool) -> bool:
        """Merge the outputs of `node` at `path` with what its `relate`
        returns; False if it waits for more structure."""
        configs = self._matching.configs((path, node))
        self._matching.refining = refine
        try:
            related = node.relate(*(configs[port].resolve() for port in node.input_ports))
        except StructureUnknown:
            if (path, node) not in self._waiting:
                self._waiting.append((path, node))
            return False
        finally:
            self._matching.refining = True
        if (path, node) in self._waiting:
            self._waiting.remove((path, node))
        if related is None:
            return True
        outputs = related if isinstance(related, tuple) else (related,)
        for port, config in zip(node.output_ports, outputs):
            try:
                configs[port].merge(config)
            except DataConfigMismatchError as error:
                raise DataConfigMismatchError(
                    f"The output {port.name} of {node.name} contradicts its "
                    f"declaration: {error}"
                ) from error
        return True

    def _relate_waiting(self, refine: bool = False) -> None:
        """Run the waiting `relate`s again until none makes progress."""
        progress = True
        while progress:
            progress = False
            for path, node in list(self._waiting):
                progress |= self._relate(path, node, refine)

    def _merge_defaults(self) -> None:
        """Merge every unconnected input that has a default with the
        configuration of the default."""
        for (path, node), configs in list(self._matching.places().items()):
            structure = self._structure(path)
            if node not in structure.nodes:
                continue
            connected = {edge.to_port for edge in structure.incoming_edges[node]}
            for port in node.input_ports:
                if port in connected or port.is_required:
                    continue
                default = DataConfiguration.of_value(port.default)
                if default is not None:
                    configs[port].merge(default)

    @contextmanager
    def _unchanged_on_mismatch(self):
        """Leave the nodes, edges and configurations as they were if the
        body raises a DataConfigMismatchError. Merging can not be undone, so
        the configurations are matched again from the declarations."""
        nodes = list(self.nodes)
        incoming = {node: list(edges) for node, edges in self.incoming_edges.items()}
        outgoing = {node: list(edges) for node, edges in self.outgoing_edges.items()}
        from_outside = list(self.edges_from_outside)
        to_outside = list(self.edges_to_outside)
        skip_connections = list(self.skip_connections)
        try:
            yield
        except DataConfigMismatchError:
            self.nodes.clear()
            self.nodes.update(nodes)
            self.incoming_edges, self.outgoing_edges = incoming, outgoing
            self.edges_from_outside = from_outside
            self.edges_to_outside = to_outside
            self.skip_connections = skip_connections
            self._rematch()
            raise

    def _rematch(self) -> None:
        """Match again after a part of the graph is gone (an edge or node
        removed or replaced, a connection that failed). Sizes inferred from
        the connections may have lost their source, so the inferred
        HyperParameters of the nodes not built yet are opened and inferred
        anew from the remaining connections; a built node keeps them, since
        its weights depend on them."""
        for node in self.nodes:
            if node.state == NodeState.UNINITIALIZED:
                for parameter in node.hyperparameters:
                    parameter.reopen()
        self._rebuild(refine=False)

    def _rebuild(self, refine: bool) -> None:
        """Match all configurations from the declarations. With `refine`,
        as at the end of a setup, also defaults of unconnected inputs, and
        `relate`s still waiting refine their unknown inputs."""
        self._matching, self._waiting = Matching(), []
        for node in self.nodes:
            self._instantiate((), node)
        for edge in self.all_edges():
            self._merge_edge((), edge)
        self._relate_waiting()
        if refine:
            self._merge_defaults()
            self._relate_waiting()
            self._relate_waiting(refine=True)

    def all_edges(self) -> list[Edge]:
        """Every edge of this graph, also those from and to outside and the
        skip connections, once each."""
        edges = []
        for edge in [e for es in self.incoming_edges.values() for e in es] + (
            self.edges_to_outside + self.skip_connections
        ):
            if edge not in edges:
                edges.append(edge)
        return edges

    # endregion

    @classmethod
    def from_function(
        cls, func: Callable, convert: bool = False
    ) -> tuple[Graph, list[list[InputPort] | InputPort], list[OutputPort | int]]:
        """Build a graph by tracking the execution of `func`.

        `func` is called once with one :class:`TrackingObject` per
        parameter; every node called on them is recorded in the new graph
        (see :meth:`tracker`).

        Args:
            func: The function to track. Its parameters become the graph
                inputs, its returned tracking objects the graph outputs.
            convert: Whether the connections may lead between nodes of
                different backends (see :meth:`connect`).

        Returns:
            tuple: A tuple ``(graph, input_ports, output_ports)`` of

                - graph (Graph): The constructed graph.
                - input_ports (list[list[InputPort] | InputPort]): For each
                  parameter of `func`, the input ports it was passed to.
                - output_ports (list[OutputPort | int]): For each returned
                  value, the output port producing it, or the index of the
                  parameter if an input is returned unchanged.

        Raises:
            ValueError: If a parameter of `func` is neither used nor returned.
        """
        graph = Graph()
        sig = inspect.signature(func)
        not_used_inputs = []
        input_ports = []
        if len(sig.parameters) > 0:
            with graph.tracker(n_tracking_vars=len(sig.parameters), convert=convert) as tracking_vars:
                if isinstance(tracking_vars, TrackingObject):
                    tracking_vars = (tracking_vars,)
                out = func(*tracking_vars)  # type: ignore
            if not tracking_vars is None:
                for i, var in enumerate(tracking_vars):
                    if len(var.to_ports) == 0:
                        not_used_inputs.append(i)
                input_ports = [var.to_ports for var in tracking_vars]  # type: ignore
        else:
            with graph.tracker(convert=convert):
                out = func()
            tracking_vars = ()
        tracking_vars_idcs = {
            var: i for i, var in enumerate(tracking_vars)  # type: ignore
        }
        if isinstance(out, tuple):
            assert all(
                isinstance(o, TrackingObject) for o in out
            ), "All outputs of the function must be TrackingObjects."
            output_ports = [
                (
                    var.last_output_port
                    if var.last_output_port is not None
                    else tracking_vars_idcs[var]
                )
                for var in out
            ]
        else:
            if out is None:
                output_ports = []
            else:
                assert isinstance(
                    out, TrackingObject
                ), "The output of the function must be a TrackingObject."
                output_ports = (
                    [out.last_output_port]
                    if out.last_output_port is not None
                    else [tracking_vars_idcs[out]]
                )
        for i in not_used_inputs:
            if i not in output_ports:
                sig_value = list(sig.parameters.values())[i]
                raise ValueError(f"""Input {sig_value} of function {func.__name__} was 
                    not used in the function body. Remove it from the function 
                    if this is desired.""")

        return graph, input_ports, output_ports  # type: ignore

    def add_node(self, node: Node, check_warning=True) -> None:
        """Add a node to this graph.

        Adding a node that is already part of the graph keeps its edges
        and data configurations.

        Args:
            node: The node to add.
            check_warning (bool, optional): Whether to check that no node with
                the same `node_id` is already part of this graph. Default is
                True.

        Raises:
            ValueError: If `check_warning` is True and a node with the same
                `node_id` already exists in this graph.
        """
        if check_warning:
            for known_node in self.nodes:
                if known_node.node_id == node.node_id:
                    raise ValueError(
                        f"Node {node.name} and ID: {node.node_id} already exists in this\
                            graph!"
                    )
        self.nodes.add(node)
        self._invalidate()
        if not node in self.incoming_edges:
            self.incoming_edges[node] = list[Edge]()
            self.outgoing_edges[node] = list[Edge]()
        self._instantiate((), node)

    def sort(self):
        """Sort the nodes topologically to determine the execution order.

        Uses Kahn's algorithm. Edges from outside of the graph do not
        count towards a node's in-degree, since their data is already
        available when the graph starts. Independent nodes keep the order
        in which they were created, so every build of a graph runs (and
        initializes) its nodes in the same order.

        Raises:
            ValueError: If a cycle is detected in the graph.
        """
        nodes = list(self.nodes)
        in_degree = {node: 0 for node in nodes}
        outgoing_connections = {node: [] for node in nodes}
        for node in nodes:
            for edge in self.incoming_edges[node]:
                if not edge.connects_to_outside:  # don't count incoming, they are ready
                    in_degree[node] += 1
                    outgoing_connections[edge.from_port.node].append(node)

        queue = deque(node for node, deg in in_degree.items() if deg == 0)
        self.sorted_nodes: list[Node] = []
        self.sorted_incoming_edges: list[dict[Port, Edge]] = []

        while queue:
            node = queue.popleft()
            self.sorted_nodes.append(node)
            input_port_edge_map = {
                edge.to_port: edge for edge in self.incoming_edges[node]
            }
            self.sorted_incoming_edges.append(input_port_edge_map)
            for out_node in outgoing_connections[node]:
                in_degree[out_node] -= 1
                if in_degree[out_node] == 0:
                    queue.append(out_node)

        # If two nodes depend on each other, they can never be added to the
        # queue, hence we can compare the length to check for cycles:
        if len(self.sorted_nodes) != len(self.nodes):
            raise ValueError("Cycle detected in computation graph!")
        self.graph_was_sorted = True

    def connect(
        self,
        from_: Node | OutputPort,
        to_: Node | InputPort,
        convert: bool = False,
    ) -> None:
        """Connect two nodes or ports within the graph.

        If nodes are passed, all output ports of `from_` are connected to
        the input ports of `to_` in order. Both nodes are added to the
        graph if needed, and the data configurations of every connected
        port pair are unified. Warns if the graph was already sorted.

        Args:
            from_: The source node or output port.
            to_: The destination node or input port.
            convert: Whether the two may compute in different backends, e.g.
                a solver in NumPy after a model in torch. Every run then
                converts the value, copying it between the host and a GPU
                where needed (listed in :attr:`transfers`). False (default)
                makes two backends an error, so no conversion happens
                unnoticed.

        Raises:
            ValueError: If the numbers of ports do not match or an input port
                is already connected.
            DataConfigMismatchError: If the data configurations of the
                connected ports are incompatible. The graph is left as it
                was: no node or edge is added.
        """
        self._check_graph_was_sorted()
        self._follow_moves()
        self._invalidate()

        def get_ports(
            inp, return_output_ports=False
        ) -> list[InputPort] | list[OutputPort]:
            if isinstance(inp, Node):
                if return_output_ports:
                    return inp.output_ports
                return inp.input_ports
            return [inp]

        from_ports = get_ports(from_, return_output_ports=True)
        to_ports = get_ports(to_, return_output_ports=False)

        from_node = from_ports[0].node
        to_node = to_ports[0].node

        if len(from_ports) != len(to_ports):
            raise ValueError(
                "When connecting two nodes directly, they should have the "
                + f"same number of output and input ports! Got node {from_node.name}"
                + f" with {len(from_ports)} output ports and node {to_node.name}"
                + f" with {len(to_ports)} input ports!"
            )

        # before doing anything, check for validity
        for to_port in to_ports:
            self._check_port_is_free(to_node, to_port)  # type: ignore

        with self._unchanged_on_mismatch():
            # Nodes must be added to the graph
            self.add_node(from_node, check_warning=False)
            self.add_node(to_node, check_warning=False)

            # Configurations are merged
            for from_port, to_port in zip(from_ports, to_ports):
                edge = Edge(from_port, to_port, convert=convert)
                self._merge_edge((), edge)
                self.incoming_edges[to_node].append(edge)
                self.outgoing_edges[from_node].append(edge)
            self._relate_waiting()

    def remove(self, obj: Node | Edge):
        """Remove a node or edge from the graph.

        Removing a node also removes all edges connected to it. All data
        configurations are matched again afterwards and the graph is marked
        as unsorted.

        Args:
            obj: The node or edge to remove.
        """
        if isinstance(obj, Node):
            if obj in self.nodes:
                self.nodes.remove(obj)
                self.incoming_edges.pop(obj, None)
                self.outgoing_edges.pop(obj, None)
                # Remove edges connected to this node
                self._remove_node_connections(self.edges_from_outside, obj)
                self._remove_node_connections(self.edges_to_outside, obj)
                self._remove_node_connections(self.skip_connections, obj)
                # Remove also all edges that other nodes have to this node
                for node in self.nodes:
                    self._remove_node_connections(self.incoming_edges[node], obj)
                    self._remove_node_connections(self.outgoing_edges[node], obj)
        else:
            # Remove the edge from the graph
            if obj in self.edges_from_outside:
                self.edges_from_outside.remove(obj)
                self.incoming_edges[obj.to_port.node].remove(obj)
            elif obj in self.edges_to_outside:
                self.edges_to_outside.remove(obj)
                self.outgoing_edges[obj.from_port.node].remove(obj)
            elif obj in self.skip_connections:
                self.skip_connections.remove(obj)
            else:
                # Remove from incoming and outgoing edges of nodes
                if obj.to_port.node in self.incoming_edges:
                    if obj in self.incoming_edges[obj.to_port.node]:
                        self.incoming_edges[obj.to_port.node].remove(obj)
                if obj.from_port.node in self.outgoing_edges:
                    if obj in self.outgoing_edges[obj.from_port.node]:
                        self.outgoing_edges[obj.from_port.node].remove(obj)
        # Merging cannot be undone, so the configurations are matched again
        # from the declarations.
        self._rematch()
        self._invalidate()
        # A graph is never sorted after a node or edge was removed, since the
        # order might have changed.
        self.graph_was_sorted = False
        self.sorted_nodes = []
        self.sorted_incoming_edges = []

    def duplicate(self) -> Graph:
        """Create a copy of this graph's structure.

        The copy shares the node objects but has its own edges and data
        configurations. It is sorted if this graph is sorted.

        Returns:
            Graph: A new graph with the same nodes and connections.
        """

        def edge_copy(edge: Edge, edge_mapping: dict[Edge, Edge]) -> Edge:
            if not edge in edge_mapping:
                new_edge = Edge(
                    edge.from_port,
                    edge.to_port,
                    connects_to_outside=edge.connects_to_outside,
                    convert=edge.convert,
                )
                edge_mapping[edge] = new_edge
            return edge_mapping[edge]

        new_graph = Graph()
        for node in self.nodes:
            new_graph.add_node(node, check_warning=False)
        # Copy edges and connections
        edge_mapping = {}
        for node in self.nodes:
            for edge in self.incoming_edges[node]:
                new_graph.incoming_edges[node].append(edge_copy(edge, edge_mapping))
            for edge in self.outgoing_edges[node]:
                new_graph.outgoing_edges[node].append(edge_copy(edge, edge_mapping))
            for edge in self.skip_connections:
                new_graph.skip_connections.append(edge_copy(edge, edge_mapping))
        for edge in self.edges_from_outside:
            new_graph.edges_from_outside.append(edge_copy(edge, edge_mapping))
        for edge in self.edges_to_outside:
            new_graph.edges_to_outside.append(edge_copy(edge, edge_mapping))
        new_graph._rebuild(refine=False)
        # Sorting
        if self.graph_was_sorted:
            new_graph.sort()
        return new_graph

    def replace_node(
        self,
        old_node: Node,
        new_node: Node,
        input_port_mapping: dict[Port, Port] | None = None,
        output_port_mapping: dict[Port, Port] | None = None,
    ):
        """Replace a node of the graph with a new node.

        All edges and skip connections of `old_node` are transferred to
        `new_node`, the data configurations are recalculated and the graph
        is marked as unsorted.

        Args:
            old_node: The node to replace.
            new_node: The node that replaces `old_node`.
            input_port_mapping: Maps input ports of `old_node` to input ports
                of `new_node`. None (default) matches them by order, which
                requires both nodes to have the same number of input ports.
            output_port_mapping: Maps output ports of `old_node` to output
                ports of `new_node`. None (default) matches them by order,
                which requires both nodes to have the same number of output
                ports.

        Raises:
            ValueError: If `old_node` is not part of the graph, `new_node`
                already is, or the numbers of ports do not match without a
                mapping.
        """
        if old_node not in self.nodes:
            raise ValueError(f"Node {old_node.name} is not part of this graph.")
        if new_node in self.nodes:
            raise ValueError(f"Node {new_node.name} is already part of this graph.")

        # Build the mapping between ports
        if input_port_mapping is None:
            if len(old_node.input_ports) != len(new_node.input_ports):
                raise ValueError(
                    f"Old node {old_node.name} and new node {new_node.name} must have "
                    "the same number of input ports."
                )
            input_port_mapping = {
                old_port: new_port
                for old_port, new_port in zip(old_node.input_ports, new_node.input_ports)
            }
        if output_port_mapping is None:
            if len(old_node.output_ports) != len(new_node.output_ports):
                raise ValueError(
                    f"Old node {old_node.name} and new node {new_node.name} must have "
                    "the same number of output ports."
                )
            output_port_mapping = {
                old_port: new_port
                for old_port, new_port in zip(
                    old_node.output_ports, new_node.output_ports
                )
            }

        # Add the new node to the graph
        self.add_node(new_node, check_warning=False)

        # Transfer incoming edges from old_node to new_node
        for edge in self.incoming_edges[old_node]:
            edge.to_port = input_port_mapping[edge.to_port]
            self.incoming_edges[new_node].append(edge)
        self.incoming_edges.pop(old_node)

        # Transfer outgoing edges from old_node to new_node
        for edge in self.outgoing_edges[old_node]:
            edge.from_port = output_port_mapping[edge.from_port]
            self.outgoing_edges[new_node].append(edge)
        self.outgoing_edges.pop(old_node)

        # Transfer skip connections involving old_node to new_node
        for edge in list(self.skip_connections):
            if edge.from_port.node == old_node:
                edge.from_port = output_port_mapping[edge.from_port]
            if edge.to_port.node == old_node:
                edge.to_port = input_port_mapping[edge.to_port]

        # Remove the old node from the graph
        self.nodes.remove(old_node)

        # Match the configurations again after replacement
        self._rematch()
        self._invalidate()

        # Mark the graph as unsorted since the structure has changed; the old
        # order still holds the replaced node.
        self.graph_was_sorted = False
        self.sorted_nodes = []
        self.sorted_incoming_edges = []

    def _remove_node_connections(self, edge_container: list[Edge], node: Node):
        """Remove all edges touching `node` from `edge_container` in place."""
        edge_list = list(edge_container)  # Create a copy
        for edge in edge_list:
            if edge.from_port.node == node or edge.to_port.node == node:
                edge_container.remove(edge)

    def _check_graph_was_sorted(self):
        """Warn if the graph is sorted, since a new edge may invalidate the
        order."""
        if self.graph_was_sorted:
            warn(
                "The graph was already sorted. Inputting a new edge may change the "
                "evaluation order, and the graph should be resorted."
            )

    def _check_port_is_free(self, to_node: Node, input_port: InputPort) -> None:
        """Raise a ValueError if `input_port` already has an incoming edge."""
        if to_node in self.incoming_edges:
            for e in self.incoming_edges[to_node]:
                if e.to_port == input_port:
                    raise ValueError(
                        f"Input port '{input_port.name}' of node '{to_node.name}' is \
                            already connected!"
                    )

    def _check_connect(
        self, user_input: InputPort | OutputPort | Node, check_input: bool = True
    ) -> InputPort | OutputPort:
        """Return `user_input` if it is a port, else the single input
        (`check_input`) or output port of the node; raise a ValueError if
        the node has more than one."""
        if isinstance(user_input, (InputPort, OutputPort)):
            return user_input
        ports = user_input.input_ports if check_input else user_input.output_ports
        if len(ports) != 1:
            raise ValueError(
                f"Node '{user_input.name}' has multiple output ports. "
                "Specify the port explicitly."
            )
        return ports[0]

    def connect_from_outside_of_graph(self, from_port: Port, to_port: InputPort, convert: bool = False):
        """Connect a port outside of this graph to an input port inside it.

        The node of `to_port` is added to this graph. The created edge
        passes data between the ports but does not increase the in-degree
        of the node of `to_port`, so that node can be evaluated at the
        start of a run.

        Args:
            from_port: The port outside of this graph that provides the data.
            to_port: The input port that receives the data.
            convert: Whether the two may be of different backends (see
                :meth:`connect`).

        Raises:
            ValueError: If `to_port` is already connected.
            DataConfigMismatchError: If the data configurations of the ports
                are incompatible. The graph is left as it was: no node or
                edge is added.
        """
        self._check_graph_was_sorted()
        to_node = to_port.node
        self._check_port_is_free(to_node, to_port)
        with self._unchanged_on_mismatch():
            self.add_node(to_node, check_warning=False)

            edge = Edge(from_port, to_port, connects_to_outside=True, convert=convert)
            self._merge_edge((), edge)
            self.edges_from_outside.append(edge)
            self.incoming_edges[to_node].append(edge)
            self._relate_waiting()

    def connect_to_outside_of_graph(self, from_port: OutputPort, to_port: Port, convert: bool = False):
        """Connect an output port inside this graph to a port outside of it.

        The node of `from_port` is added to this graph; `to_port` carries the
        value of `from_port` (see :meth:`value_of`).

        Args:
            from_port: The output port inside this graph that provides the
                data.
            to_port: The port outside of this graph that receives the data.
            convert: Whether the two may be of different backends (see
                :meth:`connect`).

        Raises:
            DataConfigMismatchError: If the data configurations of the ports
                are incompatible. The graph is left as it was: no node or
                edge is added.
        """
        self._check_graph_was_sorted()
        from_node = from_port.node
        with self._unchanged_on_mismatch():
            self.add_node(from_node, check_warning=False)
            edge = Edge(from_port, to_port, connects_to_outside=True, convert=convert)
            self._merge_edge((), edge)
            self.edges_to_outside.append(edge)
            self.outgoing_edges[from_node].append(edge)
            self._relate_waiting()

    def add_skip_connection(self, from_port: Port, to_port: Port):
        """Add a skip connection between two ports.

        The edge is not part of the topological order; `to_port` carries
        the value of `from_port` (see :meth:`value_of`), and their data
        configurations are merged.

        Args:
            from_port: The port providing the data.
            to_port: The port receiving the data.

        Raises:
            DataConfigMismatchError: If the data configurations of the ports
                are incompatible. The graph is left as it was: no edge is
                added.
        """
        with self._unchanged_on_mismatch():
            edge = Edge(from_port, to_port, connects_to_outside=True)
            self._merge_edge((), edge)
            self.skip_connections.append(edge)
        self._invalidate()

    def validate(self) -> None:
        """Check that every required input port of every node is connected.

        Raises:
            ValueError: If a required input port is not connected.
        """
        for node in self.nodes:
            for port in node.input_ports:
                throw_err = True
                if port.is_required:  # Check if Input is needed
                    for edge in self.incoming_edges[node]:
                        if edge.to_port == port:
                            throw_err = False
                            break
                    if throw_err:
                        raise ValueError(
                            f"Node '{node.name}' has required input port '{port.name}' "
                            f"that is not connected!"
                        )

    def setup(self, plan: bool = True):
        """Sort the graph, set up all nodes for evaluation, in order, and
        match their configurations.

        Every node receives this graph in its `setup` (see
        :meth:`~qewton.graphs.nodes.Node.setup`); a
        :class:`~qewton.graphs.nodes.GraphAwareNode` builds with it. A
        :class:`~qewton.graphs.control_nodes.data_processing_node.DataProcessingNode`
        is only set up if its data source node is part of this graph.

        Args:
            plan: Whether to match the configurations and plan the run now.
                False for the inner graph of a GraphNode: a graph containing
                the GraphNode matches it in place, and it plans itself when
                it is run on its own.
        """
        self.sort()
        if any(node.open_hyperparameters for node in self.nodes):
            # Sizes still open are inferred before the nodes are built.
            self._rebuild(refine=True)
        for node in self.sorted_nodes:
            if isinstance(node, DataProcessingNode) and node.data_source_node not in self.nodes:
                continue
            node.setup(self)
        # A plan made during the setups (e.g. by run_to) may hold inner graphs
        # that nodes have rebuilt since.
        if plan:
            self._make_plan()
            self._key_initial_values(draw=True)
        else:
            self._plan = None

    # region: Planning and running

    def _ensure_plan(self) -> None:
        self._follow_moves()
        self._follow_placings()
        self._follow_fixing()
        if self._plan is None:
            self._make_plan()

    @property
    def plan(self) -> Plan:
        """The evaluation steps of this graph in order, planned if needed
        (see :class:`~qewton.graphs.plan.Plan`)."""
        self._ensure_plan()
        return self._plan

    @property
    def transfers(self) -> tuple[Transfer, ...]:
        """The values a run copies between nodes placed on different devices,
        in order. Each names the port of the value, the input ports that read
        the copy (`readers`) and both devices; how long it takes is seen in a
        profiler (`Component.TRANSFER`)::

            print(*graph.transfers, sep="\\n")  # points/points → model/x: cpu → cuda:0

        A gradient through a transfer takes the way back, which is not listed.
        """
        return self.plan.transfers

    def _make_plan(self) -> None:
        """Match all configurations from the declarations and list the
        evaluation steps.

        The inner graph of a GraphNode is not run as a whole: its steps are
        inserted at the place of the GraphNode, in the order of the inner
        graph. Inputs read the place of the output that computes their
        value (see :meth:`_source`).
        """
        self._plan = None  # sources follow the nodes while planning
        self._splits = {}
        self._rebuild(refine=True)
        inner_runs: set = set()
        self._steps = self._list_steps((), inner_runs)
        self._inner_runs = frozenset(inner_runs)
        self._plan_steps()
        self._key_initial_values()

    def _plan_steps(self) -> None:
        """Plan the listed steps for the placements their nodes have."""
        self._placings = placings()
        self._placements = tuple(step.node.placement for step in self._steps)
        self._fixed = self._fixed_now()
        self._splits = {}
        outside = {
            edge.to_port: self._source((), edge.from_port) for edge in self.edges_to_outside + self.skip_connections
        }
        self._plan = plan_steps(self._steps, lambda place: self._matched_config(*place), outside)

    def _key_initial_values(self, draw: bool = False) -> None:
        """Give every node, inside GraphNodes too, the key of its initial
        values (`Node.key_initial_values`): from the path of GraphNode
        names to it and its own name, the n-th node of the same path
        numbered n, in the order of the sorted nodes; a GraphNode before the
        nodes inside it. With `draw`, the nodes draw them now, on the host
        (a graph set up as a whole), once every node has its key."""
        from qewton.graphs.control_nodes.graph_node import GraphNode

        def key(graph: Graph, path: tuple[str, ...], draw: bool) -> None:
            for node in graph.sorted_nodes:
                name = "/".join(path + (node.name,))
                if isinstance(node, GraphNode):
                    name += "/"  # numbered apart from the nodes, as the path of its inside
                occurrence = occurrences.get(name, 0)
                occurrences[name] = occurrence + 1
                number = zlib.crc32(f"{name}#{occurrence}".encode()) & 0x7FFFFFFF
                node.key_initial_values(self, number, len(path), draw)
                if isinstance(node, GraphNode):
                    key(node._graph, path + (node.name,), draw)

        for drawing in (False, True) if draw else (False,):
            occurrences: dict[str, int] = {}
            key(self, (), drawing)

    def _list_steps(self, path: tuple, inner_runs: set) -> list[Step]:
        """The steps of the nodes at `path`; adds the GraphNodes whose inner
        steps run in their place to `inner_runs`."""
        from qewton.graphs.control_nodes.graph_node import GraphNode

        structure = self._structure(path)
        if not structure.graph_was_sorted:
            structure.sort()
        owner = path[0] if path else None
        steps = []
        for node in structure.sorted_nodes:
            if isinstance(node, GraphNode) and node.runs_inner_steps:
                inner_runs.add(node)
                steps.extend(self._list_steps(path + (node,), inner_runs))
                continue
            sources = tuple(self._source(path, port) for port in node.input_ports)
            outputs = tuple((path, port) for port in node.output_ports)
            steps.append(Step(node, sources, outputs, owner or node))
        return steps

    def _execute(
        self, mode, owners=None, on_node_done=None, discretization=None, compiled=False, keep=None,
        step=None, given=None, constant=False,
    ) -> None:
        """Evaluate the listed steps, only those of `owners` if given; call
        `on_node_done` with each owning node after its last step. Remember
        `discretization`, the mesh distance the samplers run with (None when
        they sample as usual). `compiled`, `keep` and `step` as in
        :meth:`run`; `given`: values by place besides those of the last
        run (e.g. at ports outside the graph); `constant` as in :meth:`run`."""
        self._discretization = discretization
        plan = self._plan if owners is None else self._plan.of(owners)

        def node_done(owner: Node, values: dict) -> None:
            self._values = dict(values)  # the owner's values for value_of
            on_node_done(owner)

        kept = None
        if compiled and keep is not None and on_node_done is None:
            kept = frozenset(self.place_of(port) for port in keep)
        self._kept = None
        step = self._step_of(mode, step)
        # given values, it runs as part of a node, on the rank's part of them
        splits = self.splits_in(mode) if given is None else None
        self._values = plan.evaluate(
            {**self._values, **self._keys_of(plan, mode, step), **(given or {})}, mode,
            node_done if on_node_done else None, compiled=compiled, keep=kept, step=step,
            splits=splits,
        )
        self._kept = None if owners is not None else kept
        self._compiled = compiled
        self._run_splits = splits
        if constant:
            self._values = {place: _constant(value) for place, value in self._values.items()}
        plan.assign_states(self._values)

    def to(
        self,
        placement: Device | DataParallel | str | None = None,
        backend: type[Backend] | None = None,
        from_backend: type[Backend] | None = None,
    ) -> None:
        """Move the nodes of this graph, inside GraphNodes too, to the device
        of `placement` and to `backend` (see :meth:`Node.to`); None keeps
        each. Moved to another backend, the graph matches again before its
        next run, and the values of the last run are dropped. A graph
        holding nodes of several backends (e.g. a part computing in NumPy)
        moves only those of `from_backend` to `backend`, so no part moves
        unnoticed.

        Placed (`placement` given, the graph not moved as part of a node):
        on one device, or over several ranks. Placed over several ranks
        (:class:`~qewton.config.devices.DataParallel`), every rank computes
        on its own device; its sources provide the rank's part of their
        samples, and reductions over them combine across the ranks
        (:class:`~qewton.graphs.splits.Splits`), so that every rank gets the
        results over all samples. The graph then runs in every rank, as
        started by `run_on_ranks` or a launcher. A placement is not saved.

        Args:
            placement: A device, or a placement over several ranks; None
                (default) keeps each tensor on its device.
            backend: The backend to move to; None (default) keeps it.
            from_backend: The backend whose nodes move to `backend`; needed
                only if the graph holds nodes of several backends.

        Raises:
            ValueError: If the graph holds nodes of several backends and
                `from_backend` is not given; if the number of ranks running
                differs from the number of devices of the placement.
        """
        from qewton.data.dataloaders.base import DataNode
        from qewton.graphs.control_nodes.graph_node import GraphNode

        if isinstance(placement, str):
            placement = device_named(placement)
        if backend is not None and from_backend is None:
            held = self._backends_held()
            if len(held) > 1:
                names = ", ".join(sorted(b.__name__ for b in held))
                raise ValueError(
                    f"The graph holds nodes of {names}; give `from_backend` to say whose move."
                )
        with moving(self, placement, backend) as move:
            if move is None:
                return
            placed_here = placement is not None and move.root is self
            if placed_here:  # before anything moves
                for step in self.plan.evaluations:
                    if isinstance(step.node, DataNode):
                        check_ranks(backend or step.node.backend, placement)
            for node in self.nodes:
                if backend is not None and node.backend is Backend and isinstance(node, GraphNode):
                    node.inner_graph.to(placement, backend, from_backend)
                    node.to(placement, backend)  # its placement; the inner graph moved already
                elif backend is None or from_backend is None or node.backend is from_backend:
                    node.to(placement, backend)
            if backend is not None:
                self._plan, self._values, self._kept, self._compiled = None, {}, None, False
        if not placed_here:
            return
        if placement.world > 1:  # the ranks draw from the keys of rank 0
            for backend in {step.node.backend for step in self.plan.evaluations if isinstance(step.node, DataNode)}:
                self._seed = agreed(backend, self.run_seed(backend))
        self._splits = {}

    def splits_in(self, mode: EvaluationPhase) -> Splits | None:
        """What a run in `mode` divides across the ranks; None if no node is
        placed over several (see :meth:`Node.placement`)."""
        if not any(node.placement is not None and node.placement.world > 1 for node in self.nodes):
            return None
        if mode not in self._splits:
            self._splits[mode] = Splits.of(self, mode)
        return self._splits[mode]

    def evaluate(
        self,
        inputs: dict[Port, Any],
        outputs: list[Port],
        mode: EvaluationPhase = EvaluationPhase.PREDICT,
        step: int | None = None,
    ) -> list[Any]:
        """Run this graph with the given values at ports outside of it, e.g.
        the input ports of the GraphNode it is the inner graph of.

        Args:
            inputs: The value of each port outside of this graph that edges
                lead from.
            outputs: Ports whose values to return.
            mode: The evaluation phase every node is set to.
            step: The step of the run in `mode`, as in :meth:`run`.

        Returns:
            list: The value of each of `outputs` after the run.
        """
        self._ensure_plan()
        self._execute(mode, step=step, given={((), port): value for port, value in inputs.items()})
        return [self._values.get(self._plan.outside.get(port, self._source((), port))) for port in outputs]

    # endregion

    def run(
        self,
        mode: EvaluationPhase = EvaluationPhase.PREDICT,
        discretization: "float | dict[Variable, float] | None" = None,
        on_node_done: "Callable[[Node], None] | None" = None,
        until: "Node | None" = None,
        compiled: bool = False,
        keep: Iterable[Port] | None = None,
        step: int | None = None,
        constant: bool = False,
    ):
        """Run all nodes in execution order.

        Each input receives the value of its incoming edge, or its default
        if it has none. The values are kept in this graph, see
        :meth:`value_of`.

        A compiled run evaluates each maximal run of traceable nodes of one
        backend as one function compiled by the backend (see
        :class:`~qewton.graphs.plan.Plan`); it pays off for runs repeated
        often, e.g. training steps. The first compiled run of each
        evaluation phase compiles. With `keep`, only the given ports and the
        values later nodes read are kept, so the compiler may fuse the rest
        away.

        Args:
            mode: The evaluation phase every node is set to. `PREDICT`
                (default) evaluates the graph on all data in its own order,
                nodes behaving as outside of training.
            discretization: If given, every
                :class:`~qewton.data.dataloaders.sampler.point_sampler.PointSampler`
                of the graph is switched to mesh mode for this run (see
                :func:`~qewton.data.dataloaders.sampler.point_sampler.discretization_mode`):
                it outputs the vertices of a mesh of its geometry with this
                maximal vertex distance (one value, or one per geometry
                Variable) instead of sampled points. The values can then be
                drawn with ``visualize(port, run=False)``. None (default)
                samples as usual; ``visualize(port, run=False)`` then draws
                the sampled points.
            on_node_done: Called with each node of this graph once it has
                run, in execution order, e.g. to report progress.
            until: If given, only this node and the nodes it needs are run
                (unlike :meth:`run_to`, which leaves the node itself out).
            compiled: Whether to run compiled. A run reported node by node
                (`on_node_done`) runs uncompiled.
            keep: The ports whose values a compiled run keeps for
                :meth:`value_of`, besides those that later nodes read; None
                keeps all.
            step: The step of this run in `mode`; None (default) takes the
                step after the last run of `mode`. A run depends on the
                graph's seed (:meth:`seed`), its phase and its step: runs of
                the same step are repetitions of one evaluation, e.g. the
                evaluations of an L-BFGS step, with the same random numbers
                and the same batches. The phases count their steps
                separately, so a validation run does not shift the training.
            constant: Whether the values are kept as constants: derivatives
                do not follow them, and they hold no record of the
                derivatives they were computed with (e.g. torch's autograd
                graph of a Laplacian), whose memory is freed after the run.
                For evaluations, e.g. validation runs; their values stay
                readable at every port.
        """
        self._ensure_plan()
        owners = self.nodes_needed_for({until}) if until is not None else None
        if discretization is None:
            self._execute(
                mode, owners=owners, on_node_done=on_node_done, compiled=compiled, keep=keep,
                step=step, constant=constant,
            )
            return
        from qewton.data.dataloaders.sampler.point_sampler import (
            PointSampler,
            discretization_mode,
        )

        samplers = [
            node
            for node in self.sorted_nodes
            if isinstance(node, PointSampler) and (owners is None or node in owners)
        ]
        with discretization_mode(samplers, discretization):
            self._execute(
                mode,
                owners=owners,
                on_node_done=on_node_done,
                discretization=discretization,
                compiled=compiled,
                keep=keep,
                step=step,
                constant=constant,
            )

    def _build_path_to_node(self, node: Node) -> set[Node]:
        """Unordered set of all nodes `node` depends on inside this graph,
        excluding `node` itself."""
        nodes_to_run = set[Node]()
        nodes_to_check = deque[Node]([node])
        while nodes_to_check:
            n = nodes_to_check.popleft()
            if n in nodes_to_run:
                continue
            nodes_to_run.add(n)
            for edge in self.incoming_edges[n]:
                if not edge.connects_to_outside:
                    nodes_to_check.append(edge.from_port.node)
        # Remove the last node, since we want to return all nodes
        # needed to reach it
        nodes_to_run.remove(node)
        return nodes_to_run

    def run_to(
        self, last_node: Node, mode: EvaluationPhase = EvaluationPhase.PREDICT
    ) -> dict[Port, Edge]:
        """Run only the nodes `last_node` depends on, in topological order.

        `last_node` itself is not run.

        Args:
            last_node: The node to run the graph up to.
            mode: The evaluation phase every run node is set to.

        Returns:
            dict[Port, Edge]: The incoming edges of `last_node`, keyed by its
                input ports. Empty if `last_node` is not among the sorted
                nodes.
        """
        nodes_to_run = self._build_path_to_node(last_node)
        self._ensure_plan()
        self._execute(mode, owners=nodes_to_run)
        for node, edges in zip(self.sorted_nodes, self.sorted_incoming_edges):
            if node == last_node:
                return edges
        return {}

    def nodes_needed_for(self, target_nodes: set[Node]) -> set[Node]:
        """All nodes needed to produce a value for `target_nodes`,
        including the target nodes themselves. A node inside a GraphNode
        stands for the outermost GraphNode containing it, which runs whole."""
        outer = {self._outermost(node) for node in target_nodes}
        nodes_to_run = set(outer)
        for node in outer:
            nodes_to_run |= self._build_path_to_node(node)
        return nodes_to_run

    def _outermost(self, node: Node) -> Node:
        """`node` itself if it is a node of this graph, else the GraphNode of
        this graph that contains it (at any depth)."""
        if node in self.nodes:
            return node
        path = self._path_of(node, None)
        return path[0] if path else node

    def _samplers_on_path_to(self, ports: tuple[Port, ...]) -> list:
        """All PointSamplers needed to produce a value for any of `ports`,
        including their owning nodes."""
        from qewton.data.dataloaders.sampler.point_sampler import PointSampler

        nodes_to_run = self.nodes_needed_for({p.node for p in ports})
        return [n for n in nodes_to_run if isinstance(n, PointSampler)]

    def _run_nodes_needed_for(
        self, ports: tuple[Port, ...], mode: EvaluationPhase, discretization=None
    ) -> None:
        """Run every node needed to produce a value for each of `ports` in
        topological order, including the owning nodes of `ports`. Requires
        a sorted graph. `discretization`: the mesh distance the samplers are
        switched to by the caller, if any."""
        nodes_to_run = self.nodes_needed_for({p.node for p in ports})
        self._ensure_plan()
        self._execute(mode, owners=nodes_to_run, discretization=discretization)

    def diagram(self,
                depth: int = 1,
                show_port_names: bool = False,
                show_configs: bool = False) -> GraphPlot:
        """Build a diagram of this graph's structure.

        Args:
            depth: How many levels of composite nodes (subclasses of
                :class:`~qewton.graphs.control_nodes.graph_node.GraphNode`) are
                expanded inline instead of drawn as a single box.
            show_port_names: Whether the ports of nodes with more than one
                port, and those of expanded composites, are named in their
                cards.
            show_configs: Whether every edge is labeled with the axes of
                its matched data configuration; otherwise they are shown on
                hover.

        Returns:
            GraphPlot: The node-link diagram of this graph.
        """
        from qewton.visualization.plots.graph import GraphPlot

        return GraphPlot(self,
                         depth=depth,
                         show_port_names=show_port_names,
                         show_configs=show_configs)

    def visualize(
        self,
        port: Port | list[Port],
        reference: "Port | Callable | Any" = None,
        error: str | None = "signed",
        mask: Port | None = None,
        plot_type: type["Plot"] | None = None,
        max_vertex_distance: float | dict[Variable, float] = 0.05,
        device: Device | str | None = None,
        share_scale: bool = True,
        color_scale: "ColorScale | None" = None,
        controls: "list[ControlAxis]" = (),
        default_control: "type[ControlAxis] | None" = None,
        variables: list[Variable] | None = None,
        prediction_config: DataConfiguration | None = None,
        reference_config: DataConfiguration | None = None,
        mode: EvaluationPhase = EvaluationPhase.VALIDATION,
        run: bool = True,
        **plot_kwargs,
    ) -> "Layout":
        """Evaluate the graph for `port` and build plots of the result.

        Only the nodes needed to produce a value for `port` are run. The
        plots are built with :func:`~qewton.visualization.auto.auto_plot`.

        Without `reference`, every
        :class:`~qewton.data.dataloaders.sampler.point_sampler.PointSampler`
        on the path to `port` is switched to mesh mode for this run (see
        :func:`~qewton.data.dataloaders.sampler.point_sampler.discretization_mode`),
        so the result is drawn on a deterministic discretization of its
        geometry.

        With `reference`, the result is compared to reference data in a
        Reference / Prediction / Error layout. The model is evaluated at
        the points of the reference, so no interpolation is needed.

        Args:
            port: One port, or a list of ports, to visualize.
            reference: Reference data for a single `port`. One of

                - plain data (a numpy array or a backend tensor on any
                  device); requires `reference_config`. Its Variable must
                  be the exact same instance as the one of `port`'s value.
                  The model is evaluated at the points of its geometry; a
                  list of GeometryAxes, one per factor of a product domain,
                  is evaluated at all combinations of the factors' points.
                - another port of this graph (e.g. the true-output port of
                  a data loader), run together with `port`. Its Variable
                  must equal the one of `port` by name, dimension and
                  structure.
                - a callable, evaluated at the mesh-mode points of `port`.

                None (default) draws `port` alone.
            error: With `reference`, which error panel to add: ``"signed"``
                (prediction - reference, diverging colormap, symmetric scale),
                ``"absolute"`` (absolute difference, scale from 0),
                ``"relative"`` (difference divided by the reference, NaN where
                the reference is close to 0, diverging, symmetric), or None for
                no error panel. Ignored without `reference`.
            mask: A port of this graph, run together with `port`, whose
                value has one component per point of the plotted data,
                e.g. the domain mask of a data loader. Points where it is 0
                or NaN are not drawn in any panel and do not train the
                scales. None (default) draws every point.
            plot_type: Plot type passed to
                :func:`~qewton.visualization.auto.auto_plot` for every plot.
                None (default) selects it automatically.
            max_vertex_distance: Maximal vertex distance of the mesh used in
                mesh mode. A dict sets it per geometry Variable, e.g. per
                factor of a space-time domain; geometries missing from it use
                None (the coarsest mesh). Unused with plain reference data,
                and with ``run=False`` (the last run's distance is used).
            device: If given, every node needed for `port` is moved to this
                device before running, and mesh-mode points are created there.
            share_scale: With `reference`, whether the reference and prediction
                panels share one color scale. The error panel always has its
                own scale.
            color_scale: The color scale of every plot, e.g.
                ``ColorScale(vmin=0.0, vmax=1.0)`` for one fixed range. With
                `reference`, it is shared by the reference and prediction
                panels instead of the scale from `share_scale`; the error
                panel keeps its own scale. None (default) gives each plot its
                own.
            controls: Control axes for chosen dimensions, e.g.
                ``[TimeAxis(t)]``; a control on a 1D factor of a product
                geometry steps through that factor.
            default_control: Control axis class for every other dimension
                not drawn; None for auto_plot's default (a slider). Every
                control is shared by all plots whose data has its axes or
                Variable (see :class:`~qewton.visualization.auto.AutoPlots`).
            variables: Narrows `port` (and `reference`, unless it already has
                exactly this combination) to the slice of these Variables of a
                composed FeatureAxes before plotting. With more than one
                Variable, all plots share one Selector to switch between them,
                which requires them to be scalars. None (default) uses the
                Variable of `port` as declared.
            prediction_config: Used instead of the data configuration of `port`
                in this graph to build the prediction plot and to check
                `reference` against.
            reference_config: Used instead of the data configuration of a port
                `reference` in this graph. Required for plain reference data.
            mode: The evaluation phase every run node is set to; selects which
                split a data loader provides.
            run: Whether to run the nodes needed for `port` first. False
                draws the values of the last run instead, in the mode it ran
                in: on its mesh after ``run(discretization=...)``, or the
                sampled points after a run that sampled as usual (e.g. a
                scatter plot of random points). The configurations are read
                in that mode, so data and configuration agree. Not supported
                with `reference`.
            **plot_kwargs: Passed to
                :func:`~qewton.visualization.auto.auto_plot` for every plot.

        Returns:
            Layout: The plots (with `reference`: reference, prediction and
                error) arranged by
                :func:`~qewton.visualization.layout.auto_layout`; panels in one
                Overlay are named by their legend entries, panels side by side
                by their titles. Show it with ``Figure(layout).show()``.

        Raises:
            ValueError: If `reference` is given for a list of ports, plain
                reference data is given without `reference_config`, the
                Variables or shapes of prediction and reference do not match,
                `mask` has not one value per point of the data, `error` is
                unknown, or auto_plot raises.
        """
        if default_control is not None:
            plot_kwargs["default_control"] = default_control

        ports = port if isinstance(port, list) else [port]

        if reference is not None:
            if not run:
                raise ValueError(
                    "reference needs a run of its own; visualize with run=True."
                )
            if len(ports) != 1:
                raise ValueError(
                    "reference is only supported for a single port, not a list."
                )
            if (
                not isinstance(reference, Port)
                and not callable(reference)
                and reference_config is None
            ):
                raise ValueError(
                    "reference_config is required when reference is plain "
                    "data, not a Port or a callable."
                )
            return self._visualize_with_reference(
                ports[0],
                reference,
                error,
                mask,
                plot_type,
                max_vertex_distance,
                device,
                share_scale,
                color_scale,
                controls,
                variables,
                prediction_config,
                reference_config,
                mode,
                **plot_kwargs,
            )

        from qewton.data.dataloaders.sampler.point_sampler import discretization_mode
        from qewton.visualization.auto import AutoPlots
        from qewton.visualization.layout import auto_layout

        run_ports = (*ports, mask) if mask is not None else tuple(ports)
        nodes_to_run = self.nodes_needed_for({p.node for p in run_ports})
        if device is not None:
            for node in nodes_to_run:
                node.to(device)

        samplers = self._samplers_on_path_to(ports)
        combined_variable = Variable.compose(variables) if variables else None
        value = self._shared_value(variables)
        plots = AutoPlots(controls)
        # The configurations are read in the mode the values were made in:
        # in mesh mode the dims bound to the number of points of a sampler
        # have the number of mesh points. Without running, that is the mode
        # of the last run, mesh or sampled as usual.
        distance = max_vertex_distance if run else self._discretization
        mesh = (
            discretization_mode(samplers, distance, device)
            if distance is not None
            else nullcontext()
        )
        with mesh:
            if run:
                self._run_nodes_needed_for(
                    run_ports, mode=mode, discretization=max_vertex_distance
                )
            mask_values = self._mask_values(mask)

            # Move right before plotting, not before running - the sampler(s)
            # and model can stay on the set device
            for sampler in samplers:
                for sampled_geometry in sampler.sampled_geometries:
                    sampled_geometry.to_numpy()

            for p in ports:
                data = p.node.backend.to_numpy(self.value_of(p))
                config = self._with_named_features(p.get_data_configuration(self), p)
                if combined_variable is not None:
                    data, config = self._narrow_to_variable(
                        data, config, combined_variable
                    )
                data, config, panel_kwargs = self._with_mask(data, config, value, mask_values)
                plots.add(
                    data, config, plot_type, color_scale=color_scale, **panel_kwargs,
                    **plot_kwargs,
                )
        plots.check_controls()
        return auto_layout(plots.plots)

    def _mask_values(self, mask: Port | None) -> "tuple[np.ndarray, Variable] | None":
        """The value of the run port `mask` as numpy, with its Variable;
        None without a mask."""
        if mask is None:
            return None
        config = mask.get_data_configuration(self)
        variable = config.feature_axes.variables if config.feature_axes else None
        if variable is None:
            raise ValueError(f"mask {mask} has no feature Variable.")
        return np.asarray(mask.node.backend.to_numpy(self.value_of(mask))), variable

    @staticmethod
    def _with_mask(
        data: np.ndarray,
        config: DataConfiguration,
        value: "Selector | None",
        mask: "tuple[np.ndarray, Variable] | None",
    ) -> tuple[np.ndarray, DataConfiguration, dict]:
        """`data` and `config` of one panel with the mask as one more
        feature channel, and the auto_plot arguments drawing the panel's
        own value hidden by that channel."""
        if mask is None:
            return data, config, {"value": value}
        mask_data, mask_variable = mask
        if mask_data.shape[:-1] != data.shape[:-1]:
            raise ValueError(
                f"mask has shape {mask_data.shape} for data of shape {data.shape} - "
                "it needs one value per point of the plotted data."
            )
        variable = config.feature_axes.variables
        axes = tuple(
            FeatureAxes(variable * mask_variable) if isinstance(axes, FeatureAxes) else axes
            for axes in config.axes
        )
        data = np.concatenate([data, mask_data.astype(data.dtype)], axis=-1)
        value = value if value is not None else variable
        return data, DataConfiguration(*axes, dtype=config.dtype), {
            "value": value, "mask": mask_variable
        }

    @staticmethod
    def _shared_value(variables: list[Variable] | None) -> "Selector | None":
        """One Selector shared by every plot for several `variables`, so
        choosing one switches every plot; None otherwise."""
        from qewton.visualization.axes import Selector

        return Selector(variables) if variables and len(variables) > 1 else None

    @staticmethod
    def _product_reference_geometry(geometry_axes: list, samplers) -> "Geometry":
        """The points to evaluate the model at for reference data given with
        one GeometryAxes per factor of a product domain: all combinations of
        the factors' points, with the coordinates in the order of the
        samplers' own domain variable - so the reference may list its
        factors in any order, e.g. angle first for a sampler on space x
        angle."""
        from qewton.geometries.discrete.product_mesh_geometry import (
            ProductDiscreteGeometry,
        )

        factors = [axes.geometry for axes in geometry_axes]
        variable = samplers[0].geometry.variable if samplers else None
        try:
            return ProductDiscreteGeometry(factors, variable=variable)
        except ValueError as e:
            names = [f.variable.name for f in factors]
            domain = variable.name if variable is not None else "the sampler's domain"
            raise ValueError(
                f"reference_config has one GeometryAxes per factor {names}, but "
                f"they do not make up {domain}: {e} Build each factor from the "
                "same Variable as the sampler's domain."
            ) from e

    @staticmethod
    def _reference_to_numpy(reference, port: Port) -> np.ndarray:
        """Reference values as a numpy array - also from a backend tensor on
        any device (e.g. a CUDA tensor), which np.asarray can't convert."""
        if not isinstance(reference, np.ndarray):
            try:
                reference = port.node.backend.to_numpy(reference)
            except (AttributeError, TypeError):
                pass
        return np.asarray(reference)

    def _visualize_with_reference(
        self,
        port: Port,
        reference: "Port | Callable | Any",
        error: str | None,
        mask: Port | None,
        plot_type,
        max_vertex_distance: float | dict[Variable, float],
        device,
        share_scale: bool,
        color_scale,
        controls,
        variables: list[Variable] | None,
        prediction_config: DataConfiguration | None,
        reference_config: DataConfiguration | None,
        mode: EvaluationPhase,
        **plot_kwargs,
    ) -> "Layout":
        """The `reference=` case of visualize(): builds a Reference/
        Prediction[/Error] comparison instead of a single plot.

        A callable reference is evaluated at the model's own points (mesh
        mode, like the no-reference path). A Port reference is evaluated
        together with `port` in one run. Plain reference data is evaluated
        against by substituting its own geometry for the model's, so no
        interpolation is needed.
        """
        from qewton.data.dataloaders.sampler.point_sampler import (
            active_discretization_mode,
            discretization_mode,
        )
        from qewton.visualization.auto import AutoPlots
        from qewton.visualization.layout import Overlay, auto_layout
        from qewton.visualization.scales import ColorScale
        from qewton.visualization.themes import cmaps

        # A callable reference keeps its samplers in mesh mode until the
        # plots are built: the dims bound to their number of points have
        # the number of mesh points meanwhile.
        with ExitStack() as modes:
            combined_variable = Variable.compose(variables) if variables else None
            pred_config = prediction_config or port.get_data_configuration(self)
            if pred_config is None:
                raise ValueError(
                    f"{port} has no DataConfiguration - a callable reference "
                    "needs the model's own evaluation points to call itself at."
                )
            pred_variable = (
                combined_variable
                if combined_variable is not None
                else (
                    pred_config.feature_axes.variables if pred_config.feature_axes else None
                )
            )

            if callable(reference) and not isinstance(reference, Port):
                run_ports = (port, mask) if mask is not None else (port,)
                nodes_to_run = self.nodes_needed_for({p.node for p in run_ports})
                if device is not None:
                    for node in nodes_to_run:
                        node.to(device)

                samplers = self._samplers_on_path_to((port,))
                modes.enter_context(discretization_mode(samplers, max_vertex_distance, device))
                self._run_nodes_needed_for(
                    run_ports, mode=mode, discretization=max_vertex_distance
                )

                for sampler in samplers:
                    for sampled_geometry in sampler.sampled_geometries:
                        sampled_geometry.to_numpy()

                pred_data = port.node.backend.to_numpy(self.value_of(port))
                pred_config = prediction_config or port.get_data_configuration(self)
                geometry_axes = pred_config.geometry_axes
                if geometry_axes is None:
                    raise ValueError(
                        f"{port}'s own value has no GeometryAxes - a callable "
                        "reference needs the model's own evaluation points to "
                        "call itself at."
                    )
                # One GeometryAxes per factor (a product sampler): every
                # combination of their points, in the order of the data.
                geometry = (
                    self._product_reference_geometry(geometry_axes, samplers)
                    if isinstance(geometry_axes, list)
                    else geometry_axes.geometry
                )
                ref_data = self._reference_to_numpy(reference(geometry.coordinates()), port)
                ref_data = ref_data.reshape(*pred_data.shape[:-1], ref_data.shape[-1])
                ref_config = pred_config
            elif isinstance(reference, Port):
                ref_port = reference
                ref_config = reference_config or ref_port.get_data_configuration(self)
                ref_variable = (
                    ref_config.feature_axes.variables if ref_config.feature_axes else None
                )
                self._check_reference_variable(
                    port, pred_variable, ref_variable
                )

                run_ports = (port, ref_port, mask) if mask is not None else (port, ref_port)
                nodes_to_run = self.nodes_needed_for({p.node for p in run_ports})
                if device is not None:
                    for node in nodes_to_run:
                        node.to(device)

                self._run_nodes_needed_for(run_ports, mode=mode)

                pred_data = port.node.backend.to_numpy(self.value_of(port))
                pred_config = prediction_config or port.get_data_configuration(self)
                ref_data = ref_port.node.backend.to_numpy(self.value_of(ref_port))
                ref_config = reference_config or ref_port.get_data_configuration(self)
            else:
                assert reference_config is not None
                ref_config = reference_config
                ref_geometry_axes = ref_config.geometry_axes
                if ref_geometry_axes is None:
                    raise ValueError("reference_config has no GeometryAxes.")
                samplers = self._samplers_on_path_to((port,))
                if isinstance(ref_geometry_axes, list):
                    # One GeometryAxes per factor of a product domain, e.g. the
                    # parameter values and a grid of space points.
                    ref_geometry = self._product_reference_geometry(
                        ref_geometry_axes, samplers
                    )
                else:
                    ref_geometry = ref_geometry_axes.geometry

                ref_variable = (
                    ref_config.feature_axes.variables if ref_config.feature_axes else None
                )
                self._check_reference_variable(port, pred_variable, ref_variable)

                run_ports = (port, mask) if mask is not None else (port,)
                nodes_to_run = self.nodes_needed_for({p.node for p in run_ports})
                if device is not None:
                    for node in nodes_to_run:
                        node.to(device)

                with active_discretization_mode(samplers, ref_geometry):
                    self._run_nodes_needed_for(run_ports, mode=mode)

                for sampler in samplers:
                    for sampled_geometry in sampler.sampled_geometries:
                        sampled_geometry.to_numpy()

                pred_data = port.node.backend.to_numpy(self.value_of(port))
                if combined_variable is not None:
                    # Narrow using the port's own real config - pred_config is
                    # about to be replaced with ref_config below, which would
                    # otherwise already look narrowed (matching ref_variable)
                    # while pred_data itself is still shaped for the full,
                    # un-narrowed Variable.
                    pred_data, _ = self._narrow_to_variable(
                        pred_data,
                        prediction_config or port.get_data_configuration(self),
                        combined_variable,
                    )
                # The samplers evaluated ref_geometry's points as one flat batch -
                # give the prediction the reference's structure back.
                structure = tuple(ref_geometry.shape)
                if pred_data.ndim == 2 and pred_data.shape[0] == int(np.prod(structure)):
                    pred_data = pred_data.reshape(*structure, pred_data.shape[-1])
                # auto_plot() dispatches on a DataConfiguration's structural
                # type (e.g. GridGeometry vs. a plain DiscreteGeometry) -
                # port.get_data_configuration(self) still reflects the
                # sampler's own geometry type even after active_discretization_
                # mode gave it ref_geometry's points, so prediction reuses
                # ref_config directly instead.
                pred_config = ref_config
                ref_data = self._reference_to_numpy(reference, port)

            if combined_variable is not None:
                pred_data, pred_config = self._narrow_to_variable(
                    pred_data, pred_config, combined_variable
                )
                ref_data, ref_config = self._narrow_to_variable(
                    ref_data, ref_config, combined_variable
                )

            if pred_data.shape != ref_data.shape:
                raise ValueError(
                    f"prediction shape {pred_data.shape} does not match "
                    f"reference shape {ref_data.shape} - both must be evaluated "
                    "at the same points."
                )

            value = self._shared_value(variables)
            mask_values = self._mask_values(mask)
            panels = AutoPlots(controls)

            def add_panel(data, config, **kwargs):
                data, config, panel_kwargs = self._with_mask(data, config, value, mask_values)
                return panels.add(data, config, plot_type, **panel_kwargs, **kwargs, **plot_kwargs)

            reference_plot = add_panel(ref_data, ref_config, color_scale=color_scale)
            # The reference's scale (None without color) is shared if asked for.
            if share_scale or color_scale is not None:
                color_scale = reference_plot.color_scale
            add_panel(pred_data, pred_config, color_scale=color_scale)
            names = ["Reference", "Prediction"]

            if error is not None:
                if error == "signed":
                    error_data = pred_data - ref_data
                    error_scale = ColorScale(cmap=cmaps.diverging, symmetric=True)
                elif error == "absolute":
                    error_data = np.abs(pred_data - ref_data)
                    error_scale = ColorScale(vmin=0.0)
                elif error == "relative":
                    diff = pred_data - ref_data
                    threshold = 1e-8 * np.max(np.abs(ref_data))
                    with np.errstate(divide="ignore", invalid="ignore"):
                        error_data = diff / ref_data
                    error_data = np.where(np.abs(ref_data) < threshold, np.nan, error_data)
                    error_scale = ColorScale(cmap=cmaps.diverging, symmetric=True)
                else:
                    raise ValueError(
                        'error must be "signed", "absolute", "relative", or '
                        f"None, got {error!r}."
                    )
                error_kwargs = {} if reference_plot.color_scale is None else {
                    "color_scale": error_scale
                }
                add_panel(error_data, ref_config, **error_kwargs)
                names.append("Error")

            panels.check_controls()
            layout = auto_layout(panels.plots)
            for plot, name in zip(panels.plots, names):
                if isinstance(layout, Overlay):
                    plot.label = name
                else:
                    plot.title = name
            return layout

    @staticmethod
    def _with_named_features(config: DataConfiguration, port: Port) -> DataConfiguration:
        """`config`, with its features named after the node of `port` if they
        have no named Variable (e.g. the hidden neurons after a layer inside a
        network), so auto_plot can draw them; else `config` itself."""
        features = config.feature_axes
        if features is None or features.is_empty:
            return config
        variable = features.variables
        if variable is not None and not variable.is_empty and variable.name is not None:
            return config
        sizes = [getattr(dim, "size", dim) for dim in features.shape]
        if not all(isinstance(size, int) for size in sizes):
            return config
        name = port.node.name or type(port.node).__name__
        count = int(np.prod(sizes))
        # Scalars, one per feature: auto_plot draws each and selects among them.
        named = Variable.compose([Variable(f"{name}_{i + 1}", 1) for i in range(count)])
        if count == 1:
            named = Variable(name, 1)
        new_axes = tuple(
            FeatureAxes(named) if isinstance(axes, FeatureAxes) else axes
            for axes in config.axes
        )
        return DataConfiguration(*new_axes, dtype=config.dtype)

    @staticmethod
    def _narrow_to_variable(data, config: DataConfiguration, variable: Variable):
        """(data, config) narrowed to just `variable`'s own slice of a
        composed FeatureAxes - e.g. picking a model's velocity output out
        of a port declared as a combined velocity+pressure Variable. A
        no-op if `config` already names exactly `variable`."""
        current = config.feature_axes.variables if config.feature_axes else None
        if current == variable:
            return data, config
        slc = config.get_variable_slice(variable)
        narrowed_data = np.asarray(data)[slc]
        new_axes = tuple(
            FeatureAxes(variable) if isinstance(axes, FeatureAxes) else axes
            for axes in config.axes
        )
        return narrowed_data, DataConfiguration(*new_axes, dtype=config.dtype)

    @staticmethod
    def _check_reference_variable(port: Port, pred_variable, ref_variable) -> None:
        """Checks that `reference`'s Variable equals `port`'s own (name, dim
        and children, see `Variable.__eq__`)."""
        if ref_variable is None or ref_variable != pred_variable:
            raise ValueError(
                f"reference's DataConfiguration must describe the same Variable "
                f"as {port}'s own value ({pred_variable!r}) - found "
                f"{ref_variable!r} instead."
            )

    def collect_trainable_parameters(self):
        """Collect the trainable parameters of all nodes in this graph.

        Nodes in state ``NodeState.FIXED`` contribute no parameters. The
        order is the order of the nodes' `node_id`s, so it is the same in
        every process holding a copy of the graph (e.g. one per device).

        Returns:
            TrainableParametersCollection: The trainable parameters of all
                nodes.
        """
        params_collection = TrainableParametersCollection()
        for node in self.nodes:
            p = node._trainable_parameters  # pylint: disable=W0212
            if not p.empty:
                params_collection.extend(p)
        return params_collection

    @contextmanager
    def tracker(self, n_tracking_vars=1, convert: bool = False):
        """Context manager that builds this graph from node calls.

        While active, calling a node with :class:`TrackingObject` arguments
        does not compute anything but connects the node in this graph and
        returns tracking objects for its outputs. Non-tracking arguments
        become defaults of the corresponding input ports. Trackers can be
        nested; the innermost graph receives the connections.

        Args:
            n_tracking_vars (int, optional): The number of tracking objects to
                yield. Default is 1.
            convert (bool, optional): Whether the connections made may lead
                between nodes of different backends (see :meth:`connect`).
                Default is False.

        Yields:
            TrackingObject or list[TrackingObject] or None: A single tracking
                object if `n_tracking_vars` is 1, a list of them if it is
                larger, None if it is 0.

        Raises:
            RuntimeError: If the graph already contains nodes.
        """
        if len(self.nodes) > 0:
            raise RuntimeError(
                "Graph tracking can only be used on an empty graph. Please create a new\
                 graph for tracking or clear the current graph before starting tracking."
            )
        prev_tracked_graph = TrackingObject.current_graph_tracked
        prev_converting = TrackingObject.converting
        TrackingObject.current_graph_tracked, TrackingObject.converting = self, convert

        if prev_tracked_graph is None:
            Node.set_tracking(True)

        tracking_objects = [TrackingObject() for _ in range(n_tracking_vars)]
        try:
            if n_tracking_vars >= 1:
                yield tracking_objects if n_tracking_vars > 1 else tracking_objects[0]
            else:
                yield
        finally:
            TrackingObject.current_graph_tracked, TrackingObject.converting = prev_tracked_graph, prev_converting
            if TrackingObject.current_graph_tracked is None:
                Node.set_tracking(False)


class SequentialGraph(Graph):
    """Graph of nodes connected in a linear sequence.

    Each node is connected to the next one with :meth:`Graph.connect`, so
    the output ports of a node must match the input ports of its
    successor. The given order is used as execution order.

    Args:
        *nodes: The nodes in execution order.
    """

    def __init__(self, *nodes: Node):
        super().__init__()
        for i in range(len(nodes) - 1):
            self.connect(nodes[i], nodes[i + 1])
        self.sorted_nodes = list(nodes)

        # If previous loop was skipped (only one node)
        if len(self.sorted_nodes) == 1:
            self.add_node(self.sorted_nodes[0])


############################################################################
# region: Tracking
class TrackingObject:
    """Placeholder for a value flowing through a graph during tracking.

    Inside :meth:`Graph.tracker`, calling a node with tracking objects
    connects the node in the tracked graph and returns new tracking objects
    for its output ports. Arithmetic operators (``+``, ``-``, ``*``,
    ``/``, ``**``, ``@``, unary ``-``, ``abs``), indexing, item assignment
    and the methods of this class add the corresponding nodes from
    :mod:`qewton.algorithms.building_blocks` in the same way and return
    the tracking object of the result.

    Args:
        last_output_port: The output port that produces this value. None for a
            graph input that is not produced by any node.

    Attributes:
        current_graph_tracked (Graph or None): Class attribute: the graph
            currently being tracked, None outside of :meth:`Graph.tracker`.
        converting (bool): Class attribute: whether its connections may lead
            between backends (`convert` of :meth:`Graph.tracker`).
        last_output_port (OutputPort or None): The output port that produces
            this value.
        to_ports (list[InputPort]): For a graph input, the input ports it was
            passed to.
    """

    current_graph_tracked: Graph | None = None
    converting: bool = False

    def __init__(self, last_output_port: OutputPort | None = None):
        self.last_output_port: OutputPort | None = last_output_port
        self.to_ports = []

    def add_to_port(self, port: InputPort):
        """Record that this graph input is passed to `port`."""
        self.to_ports.append(port)

    def __add__(self, other):
        """Track ``self + other``."""
        from qewton.algorithms.building_blocks.math import Add

        add_node = Add()
        return add_node(self, other)

    def __radd__(self, other):
        """Track ``other + self``."""
        from qewton.algorithms.building_blocks.math import Add

        add_node = Add()
        return add_node(other, self)

    def __matmul__(self, other):
        """Track the matrix product ``self @ other``."""
        from qewton.algorithms.building_blocks.math import MatMul

        matmul_node = MatMul()
        return matmul_node(self, other)

    def __sub__(self, other):
        """Track ``self - other``."""
        from qewton.algorithms.building_blocks.math import Subtract

        subtract_node = Subtract()
        return subtract_node(self, other)

    def __neg__(self):
        """Track the negation ``-self``."""
        from qewton.algorithms.building_blocks.math import Negative

        neg_node = Negative()
        return neg_node(self)

    def __rsub__(self, other):
        """Track ``other - self``."""
        from qewton.algorithms.building_blocks.math import Subtract

        subtract_node = Subtract()
        return subtract_node(other, self)

    def __mul__(self, other):
        """Track ``self * other``."""
        from qewton.algorithms.building_blocks.math import Multiply

        multiply_node = Multiply()
        return multiply_node(self, other)

    def __rmul__(self, other):
        """Track ``other * self``."""
        from qewton.algorithms.building_blocks.math import Multiply

        multiply_node = Multiply()
        return multiply_node(other, self)

    def __pow__(self, other):
        """Track ``self ** other``."""
        from qewton.algorithms.building_blocks.math import Power

        power_node = Power()
        return power_node(self, other)

    def __rpow__(self, other):
        """Track ``other ** self``."""
        from qewton.algorithms.building_blocks.math import Power

        power_node = Power()
        return power_node(other, self)

    def __truediv__(self, other):
        """Track ``self / other``."""
        from qewton.algorithms.building_blocks.math import Divide

        divide_node = Divide()
        return divide_node(self, other)

    def __rtruediv__(self, other):
        """Track ``other / self``."""
        from qewton.algorithms.building_blocks.math import Divide

        divide_node = Divide()
        return divide_node(other, self)

    def __abs__(self):
        """Track the element-wise absolute value ``abs(self)``."""
        from qewton.algorithms.building_blocks.math import Abs

        abs_node = Abs()
        return abs_node(self)

    def norm(self, ord: float | str = 2):
        """Track the norm along the last axis.

        Args:
            ord: The order of the norm.
        """
        from qewton.algorithms.building_blocks.math import Norm

        norm_node = Norm(ord=ord)
        return norm_node(self)

    def sqrt(self):
        """Track the element-wise square root."""
        from qewton.algorithms.building_blocks.math import Sqrt

        sqrt_node = Sqrt()
        return sqrt_node(self)

    def __getitem__(self, key):
        """Track the slice ``self[key]``."""
        from qewton.algorithms.building_blocks.array_operations import Slice

        slice_node = Slice(key)
        return slice_node(self)

    def __setitem__(self, key, value):
        """Track the item assignment ``self[key] = value``."""
        from qewton.algorithms.building_blocks.array_operations import SetItem

        set_item_node = SetItem()
        return set_item_node(self, key, value)

    def dot(self, other):
        """Track the dot product with `other`.

        Args:
            other (TrackingObject): The second factor.
        """
        from qewton.algorithms.building_blocks.math import Dot

        dot_node = Dot()
        return dot_node(self, other)

    def squeeze(self, dim):
        """Track removing the dimension `dim` of size 1.

        Args:
            dim (int): The dimension to remove.
        """
        from qewton.algorithms.building_blocks.array_operations import Squeeze

        squeeze_node = Squeeze(dim)
        return squeeze_node(self)

    def unsqueeze(self, dim):
        """Track adding a dimension of size 1 at position `dim`.

        Args:
            dim (int): The position of the new dimension.
        """
        from qewton.algorithms.building_blocks.array_operations import Unsqueeze

        unsqueeze_node = Unsqueeze(dim)
        return unsqueeze_node(self)

    def as_variable(self, variable):
        """Track declaring that the features of this value are `variable`,
        e.g. ``exact_solution(t).as_variable(U)`` to compare it with a model
        of ``U``. The data is unchanged; see
        :class:`~qewton.algorithms.building_blocks.array_operations.AsVariable`.

        Args:
            variable (Variable): The Variable of the features, of the same
                size as the current ones.
        """
        from qewton.algorithms.building_blocks.array_operations import AsVariable

        as_variable_node = AsVariable(variable)
        return as_variable_node(self)

    def gradient(self, with_respect_to, differentiation=None):
        """Track the gradient of this value.

        Args:
            with_respect_to (TrackingObject): The input to differentiate with
                respect to.
            differentiation (DifferentiationMode, optional): How to
                differentiate; None (default) for the faster mode of the backend.
        """
        from qewton.algorithms.building_blocks.derivatives import Gradient

        return _differential_operator(Gradient, differentiation)(self, with_respect_to)

    def normal_derivative(self, normals, with_respect_to, differentiation=None):
        """Track the normal derivative of this value.

        Args:
            normals (TrackingObject): The normal vectors.
            with_respect_to (TrackingObject): The input to differentiate with
                respect to.
            differentiation (DifferentiationMode, optional): How to
                differentiate; None (default) for the faster mode of the backend.
        """
        from qewton.algorithms.building_blocks.derivatives import NormalDerivative

        return _differential_operator(NormalDerivative, differentiation)(self, normals, with_respect_to)

    def laplacian(self, with_respect_to, differentiation=None):
        """Track the Laplacian of this value.

        Args:
            with_respect_to (TrackingObject): The input to differentiate with
                respect to.
            differentiation (DifferentiationMode, optional): How to
                differentiate; None (default) for the faster mode of the backend.
        """
        from qewton.algorithms.building_blocks.derivatives import Laplacian

        return _differential_operator(Laplacian, differentiation)(self, with_respect_to)

    def jac(self, with_respect_to, differentiation=None):
        """Track the Jacobian of this value.

        Args:
            with_respect_to (TrackingObject): The input to differentiate with
                respect to.
            differentiation (DifferentiationMode, optional): How to
                differentiate; None (default) for the faster mode of the backend.
        """
        from qewton.algorithms.building_blocks.derivatives import Jacobian

        return _differential_operator(Jacobian, differentiation)(self, with_respect_to)

    def div(self, with_respect_to, differentiation=None):
        """Track the divergence of this value.

        Args:
            with_respect_to (TrackingObject): The input to differentiate with
                respect to.
            differentiation (DifferentiationMode, optional): How to
                differentiate; None (default) for the faster mode of the backend.
        """
        from qewton.algorithms.building_blocks.derivatives import Divergence

        return _differential_operator(Divergence, differentiation)(self, with_respect_to)

    def hessian(self, with_respect_to, differentiation=None):
        """Track the Hessian of this value.

        Args:
            with_respect_to (TrackingObject): The input to differentiate with
                respect to.
            differentiation (DifferentiationMode, optional): How to
                differentiate; None (default) for the faster mode of the backend.
        """
        from qewton.algorithms.building_blocks.derivatives import Hessian

        return _differential_operator(Hessian, differentiation)(self, with_respect_to)

    def sym_grad(self, with_respect_to, differentiation=None):
        """Track the symmetric gradient of this value.

        Args:
            with_respect_to (TrackingObject): The input to differentiate with
                respect to.
            differentiation (DifferentiationMode, optional): How to
                differentiate; None (default) for the faster mode of the backend.
        """
        from qewton.algorithms.building_blocks.derivatives import SymmetricGradient

        return _differential_operator(SymmetricGradient, differentiation)(self, with_respect_to)

    def rot(self, with_respect_to, differentiation=None):
        """Track the rotation (curl) of this value.

        Args:
            with_respect_to (TrackingObject): The input to differentiate with
                respect to.
            differentiation (DifferentiationMode, optional): How to
                differentiate; None (default) for the faster mode of the backend.
        """
        from qewton.algorithms.building_blocks.derivatives import Rotation

        return _differential_operator(Rotation, differentiation)(self, with_respect_to)

    def matrix_div(self, with_respect_to, differentiation=None):
        """Track the row-wise divergence of this value.

        Args:
            with_respect_to (TrackingObject): The input to differentiate with
                respect to.
            differentiation (DifferentiationMode, optional): How to
                differentiate; None (default) for the faster mode of the backend.
        """
        from qewton.algorithms.building_blocks.derivatives import MatrixDivergence

        return _differential_operator(MatrixDivergence, differentiation)(self, with_respect_to)

# endregion


def _differential_operator(cls, differentiation):
    """A differential operator of class `cls` in mode `differentiation`
    (None: the faster mode of the backend)."""
    from qewton.backends.grad import DifferentiationMode

    return cls(differentiation=differentiation or DifferentiationMode.AUTO)


def _is_traced(value: Any) -> bool:
    """Whether `value` is a tensor of a function being traced (see
    `ComputingBackend.is_traced`)."""
    backend = backend_of(value)
    return backend is not None and backend.is_traced(value)


def _constant(value: Any) -> Any:
    """`value` as a constant of its backend (see `Graph.run`); values of no
    backend as they are."""
    backend = backend_of(value)
    return value if backend is None else backend.constant(value)
