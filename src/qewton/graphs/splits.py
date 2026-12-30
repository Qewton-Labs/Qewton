"""How a run placed over several ranks divides its dims."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from qewton.backends.parallel import Combination
from qewton.config.axes import BatchAxes, BroadcastDim
from qewton.graphs.node_properties import NodeProperty
from qewton.graphs.nodes import InputPort
from qewton.optim.base import EvaluationPhase

if TYPE_CHECKING:
    from qewton.config.matching import Matching
    from qewton.graphs.graphs import Graph


class Combining(NamedTuple):
    """How a reduction combines across the ranks: its `combination`, over
    the divided dim at axis `axis` of its input `input` (an index among
    its inputs), whose size there is the number of the rank's elements."""

    combination: Combination
    input: int
    axis: int


class Splits:
    """The dims a run placed over several ranks divides, and what the nodes
    of its graph do with them.

    The sample dims of the sources (`DataNode.sample_axes`) are divided: each
    rank holds an equal part. A dim is the same wherever matching put it
    into the same group. At every node a divided dim reaches, the position
    it lands in among the node's declared axes decides (the convention of
    the config README, "What a node computes along its axes"):

    - under axes whose elements a node computes apart (batch axes,
      ellipses) and reappearing at an output: the node runs on its part;
      along batch axes only if the node does not mix them in the mode of the
      run (`NodeProperty.MIXES_BATCH`);
    - dropped by a reduction that declares its `Combination`: the
      reduction combines its result across the ranks;
    - else (under geometry or feature axes, dropped by another node,
      changed): the node would need the whole dim, and planning raises.

    A random source draws only its part, from the key of its step with the
    rank folded in.

    Args:
        dims: The divided dims (representatives of their groups).
        sources: The places `(path, node)` of the sources that provide a
            part of their samples.
        combining: The places of the reductions that combine, with how
            (:class:`Combining`).
        matching: The matching of the graph, which places the dims.
    """

    def __init__(self, dims: frozenset, sources: frozenset, combining: dict, matching: Matching) -> None:
        self.dims = dims
        self.sources = sources
        self.combining = combining
        self._matching = matching

    def axis_of(self, key, port) -> int | None:
        """The axis along which the value of output `port` of the node at
        `key` holds a rank's part; None if every rank holds it whole."""
        config = self._matching.configs(key)[port]
        for axis, d in enumerate(flat_dims(self._matching, config)):
            if any(_carries(self._matching, d, dim) for dim in self.dims):
                return axis
        return None

    @classmethod
    def of(cls, graph: Graph, mode: EvaluationPhase) -> Splits:
        """The splits of a run of `graph` in `mode`; the graph is set up."""
        from qewton.data.dataloaders.base import DataNode

        matching = graph._matching
        places = []
        for step in graph.plan.evaluations:
            key = (step.outputs[0][0] if step.outputs else (), step.node)
            if not matching.has_place(key):
                raise ValueError(f"{_name(key)} is not set up; set up the graph before it runs placed.")
            places.append(key)
        dims, sources = set(), set()
        for key in places:
            node = key[1]
            if isinstance(node, DataNode) and node.sample_axes is not None:
                sources.add(key)
                dims.update(_dims_of(matching, matching.at(key, node.sample_axes)))
        combining = {}
        for key in places:
            if isinstance(key[1], DataNode):
                continue
            for dim in dims:
                combination = _at(matching, key, matching.configs(key), dim, mode)
                if combination is not None:
                    combining[key] = combination
        return cls(frozenset(dims), frozenset(sources), combining, matching)

    @property
    def equal_parts(self) -> bool:
        """Whether every source provided parts of the same size on every
        rank in its last run: the divided values then have the same shapes
        on every rank."""
        return all(node.equal_parts for _, node in self.sources)


def _at(matching: Matching, key, configs: dict, dim, mode: EvaluationPhase) -> Combining | None:
    """What the node at `key` does with the divided `dim`: None if it runs
    on its part (or does not see the dim), how it combines if it does;
    raises if it needs the whole dim."""
    node = key[1]
    inputs = [config for port, config in configs.items() if isinstance(port, InputPort)]
    outputs = [config for port, config in configs.items() if not isinstance(port, InputPort)]
    if not any(_carries(matching, d, dim) for config in inputs for d in flat_dims(matching, config)):
        if any(matching.representative(d) is dim for config in outputs for d in flat_dims(matching, config)):
            raise ValueError(f"{_name(key)} makes values along a divided dim without reading it.")
        return None
    for port in node.input_ports + node.output_ports:
        for declared in port.data_configuration.axes:
            if dim not in _dims_of(matching, matching.at(key, declared)):
                continue
            if not declared.elements_apart:
                raise ValueError(
                    f"{_name(key)} mixes the elements along its {type(declared).__name__} "
                    f"of port {port.name!r}, where a divided dim lands."
                )
            if isinstance(declared, BatchAxes) and NodeProperty.MIXES_BATCH in node.properties_in(mode):
                raise ValueError(f"{_name(key)} mixes the samples of its batch in {mode.name}, a divided dim.")
    if any(_carries(matching, d, dim) for config in outputs for d in flat_dims(matching, config)):
        return None
    from qewton.algorithms.building_blocks.math import ReductionNode

    combination = node.combination if isinstance(node, ReductionNode) else None
    if combination is None:
        raise ValueError(f"{_name(key)} drops or changes a divided dim and does not combine across ranks.")
    if node.backend.on_host and node.placement is not None and node.placement.world > 1:
        raise ValueError(
            f"{_name(key)} combines a divided dim, but {node.backend.__name__} runs in one process only; "
            "reduce in the backend the ranks run in."
        )
    # the input that holds the dim itself (not broadcast from size 1)
    # counts the rank's elements
    for index, port in enumerate(node.input_ports):
        for axis, d in enumerate(flat_dims(matching, configs[port])):
            if matching.representative(d) is dim:
                return Combining(combination, index, axis)
    raise ValueError(f"{_name(key)} combines a divided dim that none of its inputs holds itself.")


def flat_dims(matching: Matching, config) -> list:
    """The dims of `config` in order, as expanded by `matching`."""
    return [d for a in matching.expand(config.axes) for d in matching.expand(a.shape)]


def _dims_of(matching: Matching, axes) -> set:
    """The representatives of the dims of `axes` (an ellipsis expanded)."""
    return {matching.representative(d) for a in matching.expand([axes]) for d in matching.expand(a.shape)}


def _carries(matching: Matching, d, dim) -> bool:
    """Whether `d` holds the divided `dim`: it is in its group, or it
    broadcasts it with a dim of size 1 or of the same group."""
    if matching.representative(d) is dim:
        return True
    if isinstance(d, BroadcastDim):
        for first, second in ((d.dim_1, d.dim_2), (d.dim_2, d.dim_1)):
            if _carries(matching, first, dim) and (matching.size(second) == 1 or _carries(matching, second, dim)):
                return True
    return False


def _name(key) -> str:
    path, node = key
    return "/".join([*(n.name for n in path), node.name])
