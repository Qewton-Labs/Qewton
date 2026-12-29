"""Callbacks that evaluate graphs and functions or cache data during
training."""

from contextlib import ExitStack
from typing import Any, Callable

from qewton.backends import resolve_backend
from qewton.optim.trainer.callbacks.base_callback import Callback
from qewton.optim.trainer.training_controllers import TrainerState, OptimizationPhase
from qewton.optim.trainer.training_step import NodeIterations
from qewton.optim.base import EvaluationPhase
from qewton.graphs.graphs import Graph
from qewton.graphs.node_set import nodes_inside
from qewton.constraints.base import Constraint
from qewton.data.dataloaders.base import DataNode


def _with_constant_parameters(state: TrainerState):
    """The context in which the parameters of the current optimization
    phase are constants (``grad.constant``): an evaluation keeps no
    derivatives with respect to them (e.g. autograd graphs in torch)."""
    phase = state.current_optimization_phase
    parameters = None if phase is None else phase.parameters
    if parameters is None:
        return ExitStack()
    values = parameters.values()
    return parameters.bound([resolve_backend(value).grad.constant(value) for value in values])


def _record_losses(state: TrainerState, phase: EvaluationPhase, entries) -> None:
    # Writes (key, owner, loss) entries into state.losses[phase]. Raises
    # ValueError if two different owners share a key.
    owners: dict[str, Any] = {}
    for key, owner, loss in entries:
        if key in owners and owners[key] is not owner:
            raise ValueError(
                f"Two different losses are named {key!r}, so one would "
                "overwrite the other. Give them distinct names."
            )
        owners[key] = owner
        state.losses[phase][key] = loss


def _data_nodes(nodes) -> list[DataNode]:
    """The data nodes among `nodes` and inside them."""
    return [node for node in nodes_inside(nodes) if isinstance(node, DataNode)]


class GraphEvalCallback(Callback):
    """Callback that runs graphs and records the losses of constraints.

    Every `evaluation_interval` steps, all graphs are evaluated in
    `evaluation_phase` and the loss of each constraint is stored in
    ``state.losses[evaluation_phase]`` under the constraint name.

    A graph runs once for every batch of the phase, and the loss is the mean over the batches weighted by their sizes: that
    over all samples, for a loss that is a mean over samples. A constraint
    counts the batches of the data it depends on (of the node with the
    most batches), so another one in the graph may need more runs. A graph
    without a fixed set of samples (e.g. of samplers only) runs once.

    In the training phase, a graph runs once, on the batch of the step, and
    the losses include the constraint weights.

    The parameters are constants in these runs (``grad.constant``): they
    keep no derivatives with respect to them; the graphs keep the values of
    the runs as constants (``Graph.run``), so the memory of derivatives
    computed in them is freed after the run.

    Args:
        graphs: The graphs to run.
        evaluation_phase: The phase the graphs are run in and the losses are
            recorded for.
        constraints: The constraints whose losses are recorded.
        evaluation_interval (int, optional): The number of steps between
            evaluations. Defaults to 1.
        priority (int, optional): The priority of this callback. Defaults to 0.
        compiled (bool, optional): Whether the graphs run compiled, keeping
            only the losses of the constraints (see :meth:`Graph.run`).
            Defaults to False.

    Attributes:
        graphs (set of Graph): The graphs to run.
        evaluation_phase (EvaluationPhase): The phase of the evaluation.
        evaluation_interval (int): The number of steps between evaluations.
        constraints (list or set of Constraint): The constraints whose losses
            are recorded.
    """

    def __init__(
        self,
        graphs: set[Graph],
        evaluation_phase: EvaluationPhase,
        constraints: list[Constraint] | set[Constraint],
        evaluation_interval=1,
        priority=0,
        compiled: bool = False,
    ) -> None:
        super().__init__(priority)
        self.graphs = graphs
        self.evaluation_phase = evaluation_phase
        self.evaluation_interval = evaluation_interval
        self.constraints = constraints
        self.compiled = compiled

    def training_step(self, phase_idx: int, state: TrainerState):
        """Run the graphs and record the losses, if the step is due.

        Args:
            phase_idx: The step index within the current optimization phase.
            state: The trainer state the losses are written to.

        Raises:
            ValueError: If two different constraints have the same name or
                one is in none of the graphs.
        """
        if phase_idx % self.evaluation_interval == 0:
            losses: dict[Constraint, Any] = {}
            with _with_constant_parameters(state):
                for graph in self.graphs:
                    losses.update(self._losses_of(graph, state.iteration))
            for constraint in self.constraints:
                if constraint not in losses:
                    raise ValueError(f"{constraint.name} is part of none of the graphs.")
            _record_losses(state, self.evaluation_phase, ((c.name, c, losses[c]) for c in self.constraints))

    def _losses_of(self, graph: Graph, iteration: int) -> dict[Constraint, Any]:
        """The losses of the constraints of `graph` at `iteration`."""
        phase, training = self.evaluation_phase, self.evaluation_phase == EvaluationPhase.TRAIN
        constraints = [c for c in self.constraints if c in graph.nodes]
        if training:
            sizes = {c: [1] for c in constraints}
        else:
            sizes = {c: self._batch_sizes(graph, c) for c in constraints}
        runs = max(map(len, sizes.values()), default=1)
        if not training:  # those of the batches of these runs
            sizes = {c: self._batch_sizes(graph, c, iteration * runs) for c in constraints}
        losses: dict[Constraint, Any] = {}
        for run in range(runs):
            graph.run(
                phase,
                compiled=self.compiled,
                keep=[c.loss_port for c in constraints],
                step=iteration * runs + run,
                constant=True,
            )
            for c in constraints:
                if run < len(sizes[c]):
                    share = sizes[c][run] / sum(sizes[c])
                    loss = c.get_loss(graph, training, training_iteration=iteration) * share
                    losses[c] = losses[c] + loss if c in losses else loss
        return losses

    def _batch_sizes(self, graph: Graph, constraint: Constraint, first: int = 0) -> list[int]:
        """The sizes of the batches `constraint` is averaged over, from the
        run of step `first` on."""
        data_nodes = _data_nodes(graph.nodes_needed_for({constraint}))
        sizes = [node.batch_sizes_in(self.evaluation_phase, first) for node in data_nodes]
        return max(sizes, key=len, default=[1])


class FunctionEvalCallback(Callback):
    """Callback that records the values of functions as losses.

    Every `evaluation_interval` steps, the nodes are set to the mode of
    `evaluation_phase` (e.g. batch norms normalize by the batch and update
    their running statistics in `TRAIN` only) and to the trainer's
    iteration as step (:meth:`~qewton.graphs.nodes.Node.set_step`), then
    each function is called with the step index and the trainer state, and
    its result is stored in ``state.losses[evaluation_phase]`` under the
    function's name. The functions draw random numbers from a key of
    `seed`, the phase and the iteration (``random.keyed``), so all
    evaluations of one optimization step (e.g. of L-BFGS) draw the same.

    Args:
        functions: The functions to evaluate.
        evaluation_phase: The phase the values are recorded for.
        evaluation_interval (int, optional): The number of steps between
            evaluations. Defaults to 1.
        priority (int, optional): The priority of this callback. Defaults to 0.
        nodes (list[Node], optional): The nodes the functions evaluate.
            Defaults to none.
        seed (int | None, optional): The seed of the keys the functions
            draw from in the backends of `nodes`. None (default) draws it
            from the backend's generator at the first evaluation, so
            `set_seed` determines it.

    Attributes:
        functions (list of callable): The functions to evaluate.
        evaluation_phase (EvaluationPhase): The phase the values are recorded
            for.
        evaluation_interval (int): The number of steps between evaluations.
        nodes (list[Node]): The nodes set to the mode of the phase.
    """

    def __init__(
        self,
        functions: list[Callable[[int, TrainerState], Any]],
        evaluation_phase: EvaluationPhase,
        evaluation_interval=1,
        priority=0,
        nodes: list | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(priority)
        self.functions = functions
        self.evaluation_phase = evaluation_phase
        self.evaluation_interval = evaluation_interval
        self.nodes = nodes or []
        self.iterations = NodeIterations(self.nodes, evaluation_phase, seed)

    def training_step(self, phase_idx: int, state: TrainerState):
        """Evaluate the functions and record their values, if the step is
        due.

        Args:
            phase_idx: The step index within the current optimization phase.
            state: The trainer state the values are written to.

        Raises:
            ValueError: If two different functions have the same name.
        """
        if phase_idx % self.evaluation_interval == 0:
            with self.iterations.at(state.iteration), _with_constant_parameters(state):
                values = [fn(phase_idx, state) for fn in self.functions]
            _record_losses(
                state,
                self.evaluation_phase,
                ((fn.__name__, fn, value) for fn, value in zip(self.functions, values)),
            )


class CacheDataCallback(Callback):
    """Callback that caches the data of data nodes from a given phase on.

    When `phase_to_start_cache` starts, ``cache`` is called on every data
    node, so they provide the same data from then on, e.g. for an LBFGS
    phase.

    Args:
        data_nodes: The data nodes to cache.
        phase_to_start_cache: The optimization phase at whose start the data is
            cached.
        cache_batches: The number of batches to cache.
        priority (int, optional): The priority of this callback. Defaults to 0.

    Attributes:
        data_nodes (list of DataNode): The data nodes to cache.
        phase_to_start_cache (OptimizationPhase): The phase at whose start the
            data is cached.
        cache_batches (int): The number of batches to cache.
    """

    def __init__(
        self,
        data_nodes: list[DataNode],
        phase_to_start_cache: OptimizationPhase,
        cache_batches: int = 1,
        priority=0,
    ) -> None:
        self.data_nodes = data_nodes
        self.phase_to_start_cache = phase_to_start_cache
        self.cache_batches = cache_batches
        super().__init__(priority)

    def on_optimization_phases_start(self, state: TrainerState):
        """Cache the data if `phase_to_start_cache` is starting.

        Args:
            state: The trainer state.
        """
        if state.current_optimization_phase == self.phase_to_start_cache:
            for d_node in self.data_nodes:
                d_node.cache(self.cache_batches)