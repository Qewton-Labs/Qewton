"""The losses of an optimization step as a function, which a backend can
compile with the gradient and the update."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from contextlib import ExitStack, contextmanager
from typing import Any, Callable, Iterator

from qewton.backends.optim import Compilation, Losses, RunInputs
from qewton.config import dtypes as qd
from qewton.backends.base import Backend
from qewton.graphs.plan import in_backend, run_key_place
from qewton.optim.base import EvaluationPhase


class TrainingStep(ABC):
    """The losses of one optimization step as a function of the parameter
    values, the states and the run inputs.

    `inputs` prepares on the host what a step needs from outside (batches,
    keys, constraint weights), `losses` computes the losses from them,
    without writing into nodes, graphs or the trainer state, so a backend
    may compile it with the gradient and the update (see
    :meth:`~qewton.backends.optim.OptimBackend.step_function`).

    Attributes:
        compilation: How the backend compiles the step
            (:class:`~qewton.backends.optim.Compilation`).
    """

    compilation: Compilation = Compilation.NONE

    def __init__(self, parameters, state_nodes: list) -> None:
        self.parameters = parameters
        self.state_nodes = state_nodes

    @abstractmethod
    def inputs(self, iteration: int, phase_idx: int, state) -> RunInputs:
        """The run inputs of the step of the trainer's `iteration`
        (`phase_idx`-th of its optimization phase), prepared on the host."""

    @property
    def layout(self) -> tuple:
        """What the function of the step is made of beyond its inputs; the
        backend's step function is made anew when it changes."""
        return ()

    @abstractmethod
    def _losses(self, inputs: RunInputs) -> Losses:
        """The losses, with the parameters and states bound."""

    def losses(self, values: list, states: list, inputs: RunInputs) -> tuple[Losses, list]:
        """The losses and the states after the evaluation, for the
        parameter `values` (in the order of the trainer's parameters) and
        the `states` of the StateNodes."""
        with self._bound(values, states):
            losses = self._losses(inputs)
            new_states = [node.value for node in self.state_nodes]
        return losses, new_states

    def finish(self) -> None:
        """Called after the step with its results assigned."""

    @contextmanager
    def _bound(self, values: list, states: list) -> Iterator[None]:
        with self.parameters.bound(values), ExitStack() as stack:
            for node, state in zip(self.state_nodes, states):
                stack.enter_context(node.bound_to(state))
            yield


class _GraphPart:
    """The steps of one training graph, whose `constraints` it records and
    whose `objectives` (some of them) it adds to the total: those run on the host before the
    function (`host`: data, samplers) and those of the function, with the
    places the function reads from the host, the nodes that run in the
    function from their step inputs, the backends whose run keys it derives
    and the places of the losses.

    The split follows which nodes run inside the step
    (:attr:`~qewton.graphs.nodes.Node.runs_in_step`); it is made anew when
    that changes (e.g. a sampler starts serving a cache), see `layout`."""

    def __init__(self, graph, constraints: list, objectives: list, bound: set) -> None:
        self.graph, self.constraints, self.objectives, self.bound = graph, constraints, objectives, bound
        self.loss_places = [graph.place_of(c.loss_port) for c in constraints]
        self.host_values: dict = {}
        #: Makes a value of the host one the function takes.
        self.taken: Callable[[Any], Any] = lambda value: value
        self.layout: tuple = ()
        self._split()

    def _current_layout(self) -> tuple:
        return tuple(step.node.runs_in_step for step in self.graph.plan.evaluations if not step.sources)

    def _split(self) -> None:
        self.host, self.function = self.graph.plan.split(self.bound)
        host_places = {place for step in self.host.steps for place in step.outputs}
        self.reads = tuple(place for place in self.function.reads_from_outside() if place in host_places)
        self.in_step = [step for step in self.function.steps if step.inputs is not None]
        self.key_backends = self.function.random_backends
        # keys on the host (torch, portable keys) are derived there
        self.keys_on_host = any(b.random.keys_on_host() for b in self.key_backends)
        self.layout = self._current_layout()

    def inputs(self, iteration: int) -> tuple[list, list, list]:
        """The fixed and the varying run inputs and the keys of the step of
        `iteration`."""
        if self._current_layout() != self.layout:
            self._split()
        train = EvaluationPhase.TRAIN
        host_keys = self.graph.run_keys(self.host, train, iteration)  # counts the run
        self.host_values = self.host.evaluate(host_keys, train, step=iteration, splits=self.graph.splits_in(train))
        fixed, varying = [], []
        for step in self.in_step:
            step.node.set_mode(train)
            step.node.set_step(iteration)
            try:
                with step.scoped():
                    node_fixed, node_varying = step.node.step_inputs()
            finally:
                step.node.set_step(None)
            fixed.append(list(node_fixed))
            varying.append(list(node_varying))
        if self.keys_on_host:
            keys = [self.graph.run_key(b, train, iteration) for b in self.key_backends]
        else:
            for backend in self.key_backends:  # drawn here, not while a compiled step traces
                self.graph.run_seed(backend)
            keys = [b.random.fold_data(iteration) for b in self.key_backends]
        return fixed, [[self.taken(self.host_values[place]) for place in self.reads], varying], keys

    def losses(self, fixed: list, varying: list, keys: list, weights: list,
               compiled_regions: bool) -> Losses:
        """The losses of the constraints; the total is the sum of the
        objectives times their `weights`."""
        host_values, node_varying = varying
        given = dict(zip(self.reads, host_values))
        for step, node_fixed, values in zip(self.in_step, fixed, node_varying):
            given[step.inputs] = (tuple(node_fixed), tuple(values))
        for backend, data in zip(self.key_backends, keys):
            key = data if self.keys_on_host else self.graph.run_key(backend, EvaluationPhase.TRAIN, data)
            given[run_key_place(backend)] = key
        values = self.function.evaluate(
            given, EvaluationPhase.TRAIN, compiled=compiled_regions, keep=self.loss_places,
            splits=self.graph.splits_in(EvaluationPhase.TRAIN),
        )
        self.function.assign_states(values)
        losses = {c.name: values[place] for c, place in zip(self.constraints, self.loss_places)}
        total = 0
        for objective, weight in zip(self.objectives, weights):
            loss, backend = losses[objective.name], objective.backend
            total = total + loss * backend.cast_dtype(weight, backend.dtype_of(loss))
        return Losses(total, losses)


class GraphTrainingStep(TrainingStep):
    """The training step of graphs: it minimizes the sum of the losses of
    the objectives times their weights, and records the losses of all
    training constraints.

    The steps of each graph without inputs (data loaders, samplers, fixed
    parameters) and the untraceable ones fed only by them run on the host
    before the step (:meth:`~qewton.graphs.plan.Plan.split`); their values,
    the keys of the run and the weights are the run inputs. The other
    steps are the function. A run is step `iteration` of the training phase
    (:meth:`~qewton.graphs.graphs.Graph.run`), so all evaluations of one
    optimization step (e.g. of L-BFGS) see the same batches and random
    numbers.

    Args:
        graphs: The training graphs.
        constraints: The constraints whose losses are recorded.
        objectives: Those of them that are optimized.
        parameters: The trainable parameters of the trainer.
        state_nodes: The StateNodes of the trainer.
        backend: The backend of the parameters (makes the weights arrays).
        device: The device of the weights of constraints never placed; the
            others lie on the device of their constraint.
        compile: How the step is compiled (:class:`~qewton.backends.optim.Compilation`;
            True is `STEP`, False `NONE`). `STEP` runs as `REGIONS` if a
            step of the function is not traceable in one backend (with a
            warning naming the node).

    Raises:
        ValueError: If the parameters lie on several devices; if the nodes
            cannot run with their placements
            (:meth:`~qewton.graphs.plan.Plan.check_placements`); if `STEP`
            would compute on several devices and the backend compiles for one;
            if an objective depends on a parameter through steps no gradient passes
            (:meth:`~qewton.graphs.plan.Plan.undifferentiable`).
    """

    def __init__(self, graphs, constraints, objectives, parameters, state_nodes: list, backend, device,
                 compile: bool | Compilation) -> None:
        super().__init__(parameters, state_nodes)
        bound = {group.node for group in parameters} | set(state_nodes)
        self.parts = [
            _GraphPart(graph, *([c for c in cs if c in graph.nodes] for cs in (constraints, objectives)), bound)
            for graph in graphs
        ]
        self.backend, self.device = backend, device
        blocking = next(
            (node for part in self.parts if (node := part.function.untraceable()) is not None), None
        )
        requested = Compilation.of(compile)
        devices = {group.node.device for group in parameters} - {None}
        if len(devices) > 1:
            raise ValueError(
                f"The parameters to train lie on several devices ({', '.join(sorted(map(str, devices)))}); an "
                "optimizer updates parameters on one device. Place their nodes alike."
            )
        for part in self.parts:
            part.graph.plan.check_placements()
            self._check_gradients(part)
            if (requested is Compilation.STEP and part.function.spans_devices
                    and not backend.optim.steps_over_devices):
                raise ValueError(
                    f"{backend.__name__} compiles a whole training step for one device only, but the nodes "
                    "of a training graph compute on several; train with compile=Compilation.REGIONS."
                )
        #: How the step is compiled.
        self.compilation = requested
        if requested is Compilation.STEP and blocking is not None:
            self.compilation = Compilation.REGIONS
        self._compiled_regions = self.compilation is Compilation.REGIONS
        if requested is Compilation.STEP and blocking is not None:
            warnings.warn(
                f"The training step runs compiled by regions, not as a whole: {blocking.name} "
                f"cannot be traced, or computes in another backend that {backend.__name__} does not compile.",
                RuntimeWarning,
                stacklevel=2,
            )
        self._weights: dict[str, tuple[float, Any]] = {}
        if self.compilation is Compilation.STEP:  # arrays of NumPy nodes become its inputs
            for part in self.parts:
                part.taken = lambda value: in_backend(value, backend, next(iter(devices), device))

    def _check_gradients(self, part: _GraphPart) -> None:
        """Raise if a loss of `part` is of another backend than the
        parameters, or if no gradient passes from an objective to a parameter
        it depends on (a loss only recorded needs none)."""
        plan = part.graph.plan
        nodes = {group.node for group in self.parameters}
        for constraint, loss in zip(part.constraints, part.loss_places):
            if constraint.backend not in (Backend, self.backend):
                raise ValueError(
                    f"The loss {constraint.name} is of {constraint.backend.__name__}, but the parameters are of "
                    f"{self.backend.__name__}; compute it there."
                )
            if constraint not in part.objectives or len({s.node.backend for s in plan.evaluations} - {Backend}) < 2:
                continue
            for step in plan.evaluations:
                blocked = None
                if step.node in nodes and step.outputs:
                    blocked = plan.between(step.outputs[0], loss).undifferentiable()
                if blocked is not None:
                    raise ValueError(f"The loss {constraint.name} cannot train {step.node.name}: {blocked}")

    def _weight(self, constraint, iteration: int) -> Any:
        """The weight of `constraint` at `iteration` as array, made anew only
        when it changes."""
        value = float(constraint.weight.value)
        if constraint.activation_condition is not None:
            value *= constraint.activation_condition(iteration)
        cached = self._weights.get(constraint.name)
        if cached is None or cached[0] != value:
            cached = (value, self.backend.build_tensor(value, dtype=qd.Float32, device=constraint.device or self.device))
            self._weights[constraint.name] = cached
        return cached[1]

    @property
    def transfers(self) -> tuple:
        """The values each step copies between devices
        (:attr:`~qewton.graphs.graphs.Graph.transfers`)."""
        return tuple(transfer for part in self.parts for transfer in part.graph.transfers)

    @property
    def layout(self) -> tuple:
        """Which nodes run inside the step; the backend's step function is
        made anew when it changes."""
        return tuple(part.layout for part in self.parts)

    def inputs(self, iteration: int, phase_idx: int, state) -> RunInputs:
        fixed, varying, keys = zip(*(part.inputs(iteration) for part in self.parts))
        weights = [[self._weight(c, iteration) for c in part.objectives] for part in self.parts]
        splits = [part.graph.splits_in(EvaluationPhase.TRAIN) for part in self.parts]
        equal_parts = all(s is None or s.equal_parts for s in splits)
        return RunInputs(list(fixed), [list(varying), weights], list(keys), equal_parts)

    def _losses(self, inputs: RunInputs) -> Losses:
        total, by_name = 0, {}
        part_varying, weights = inputs.varying
        for part, fixed, varying, keys, part_weights in zip(
            self.parts, inputs.fixed, part_varying, inputs.keys, weights
        ):
            losses = part.losses(fixed, varying, keys, part_weights, self._compiled_regions)
            total = total + losses.total
            by_name.update(losses.by_name)
        return Losses(total, by_name)

    def finish(self) -> None:
        for part in self.parts:
            part.graph.remember(part.host_values, part.graph.splits_in(EvaluationPhase.TRAIN))


class NodeIterations:
    """The iterations of a phase in which functions evaluate nodes outside
    a graph: in each, the nodes are set to the phase and the iteration
    (:meth:`~qewton.graphs.nodes.Node.set_step`), and the backend of each
    node draws random numbers from a key of `seed`, the phase and the
    iteration (``random.keyed``).

    Args:
        nodes: The nodes the functions evaluate.
        phase: The evaluation phase.
        seed: The seed; None draws it from the backend's generator at the
            first iteration, so `set_seed` determines it.
    """

    def __init__(self, nodes: list, phase: EvaluationPhase, seed: int | None = None) -> None:
        self.nodes, self.phase, self.seed = nodes, phase, seed
        self.backends = sorted({node.backend for node in nodes}, key=lambda b: b.__name__)

    @contextmanager
    def at(self, iteration: int) -> Iterator[None]:
        """The context of `iteration`."""
        for node in self.nodes:
            node.set_mode(self.phase)
            node.set_step(iteration)
        try:
            with self._keyed(iteration):
                yield
        finally:
            for node in self.nodes:
                node.set_step(None)

    def _keyed(self, iteration: int) -> ExitStack:
        stack = ExitStack()
        if not self.backends:
            return stack
        if self.seed is None:
            self.seed = self.backends[0].random.seed()
        for backend in self.backends:
            random = backend.random
            phase_key = random.fold_in(random.key(self.seed), self.phase.value)
            stack.enter_context(random.keyed(random.fold_in(phase_key, iteration)))
        return stack


class FunctionTrainingStep(TrainingStep):
    """The training step of functions: the value of each function (called
    with the index of the step in its phase and the trainer state) is the
    loss of its name; the step minimizes their sum. The nodes are set to the training phase and the step,
    and the functions draw random numbers from a key of `seed`, the phase
    and the iteration (``random.keyed``). Runs eagerly.

    Args:
        functions: The functions.
        nodes: The nodes the functions evaluate.
        parameters: The trainable parameters of the trainer.
        state_nodes: The StateNodes of the trainer.
        seed: The seed of the keys (see :class:`NodeIterations`).
    """

    def __init__(self, functions: list[Callable], nodes: list, parameters, state_nodes: list,
                 seed: int | None = None) -> None:
        super().__init__(parameters, state_nodes)
        self.functions, self.nodes = functions, nodes
        self.names = [fn.__name__ for fn in functions]
        if len(set(self.names)) != len(self.names):
            raise ValueError(
                "Two different losses have the same name, so one would overwrite the other. "
                "Give them distinct names."
            )
        self.iterations = NodeIterations(nodes, EvaluationPhase.TRAIN, seed)

    def inputs(self, iteration: int, phase_idx: int, state) -> RunInputs:
        return RunInputs([], [iteration, phase_idx, state], [])

    def _losses(self, inputs: RunInputs) -> Losses:
        iteration, phase_idx, state = inputs.varying
        with self.iterations.at(iteration):
            losses = dict(zip(self.names, (fn(phase_idx, state) for fn in self.functions)))
        return Losses(sum(losses.values()), losses)
