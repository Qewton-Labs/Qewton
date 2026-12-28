"""Trainer that trains models defined as graphs."""

import warnings

from qewton.backends.optim import Compilation
from qewton.optim.trainer.base_trainer import Trainer
from qewton.optim.trainer.callbacks.base_callback import Callback
from qewton.optim.trainer.callbacks.progressbar_callback import ProgressBarCallback
from qewton.optim.trainer.callbacks.training_callbacks import GraphEvalCallback
from qewton.optim.trainer.training_controllers import OptimizationPhase
from qewton.optim.trainer.training_step import GraphTrainingStep
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.base import EvaluationPhase
from qewton.graphs import Graph
from qewton.graphs.node_set import NodeSet
from qewton.graphs.nodes import Node, NodeState
from qewton.constraints.base import Constraint
from qewton.backends.parallel import run_on_ranks
from qewton.config.devices import DataParallel, Device, cpu
from qewton.data.dataloaders.base import DataNode


def _trained_on_rank(trainer: "GraphBasedTrainer", show_progress: bool):
    """Train `trainer` in this rank; what rank 0 reached (see
    `GraphBasedTrainer._training`), None on the other ranks."""
    trainer.run(show_progress)
    return trainer._training() if trainer.train_state.is_main_process else None


def _trainable(backend, value):
    """`value` as a trainable parameter value of `backend`."""
    return backend.param.initialize(backend.grad.constant(value))


class GraphBasedTrainer(Trainer):
    """Trainer that evaluates graphs to train the models inside them.

    The trainer collects the constraints of all graphs. Each graph
    containing a training objective is evaluated in the training phase.
    Other constraints are assigned to training and/or validation according
    to their ``evaluated_in_mode`` and the phases for which the graph's data
    nodes provide data. Constraints with the same name are renamed
    (``"PDE"``, ``"PDE_2"``, ...) in the order of `training_objectives`,
    then of creation, since losses are recorded by constraint name.

    Args:
        optimization_phases: One or more optimization phases defining the
            training workflow.
        graphs: All graphs considered by this trainer.
        training_objectives: The constraints whose losses are optimized. Their
            ``evaluated_in_mode`` must be ``TRAIN`` or ``ALWAYS``.
        callbacks: Additional callbacks.
        validation_interval: The number of iterations between validation
            evaluations. Each evaluates one batch of the validation data; a
            warning says so where the data has more.
        device: The device to train on, e.g. ``"cpu"`` or ``"cuda"``; or a
            placement over several devices
            (:class:`~qewton.config.devices.DataParallel`): every rank (a
            process per device) trains on its part of the samples, the
            gradients averaged over the ranks. Called in one process,
            :meth:`run` starts the ranks itself and afterwards holds the
            trained parameters on the first device and the train state of
            rank 0, as after a training on one device; under a launcher
            (every process runs the script) each process is a rank.
        save_path: Directory or file path where training results are stored.
        progress_bar: The progress bar callback. If ``None``, a default
            :class:`~qewton.optim.trainer.callbacks.progressbar_callback.ProgressBarCallback`
            is used.
        enable_logging (bool, optional): Whether training logs are recorded.
            Defaults to ``True``.
        log_interval (int, optional): The number of iterations between log
            outputs. Defaults to 100.
        compile (bool or Compilation, optional): How training and validation
            run compiled (:class:`~qewton.optim.Compilation`, the same in
            every backend): `STEP` (or True) compiles a training step as a
            whole, with gradient and update; `REGIONS` compiles the regions
            of traceable nodes one by one and compiles faster; False runs
            eagerly. A step that cannot be compiled as a whole runs as
            `REGIONS`, with a warning naming the reason. Validation runs
            compiled by regions unless False (see :meth:`Graph.run`).
            Compiling costs time once at the start (and for every new shape
            of the batches, e.g. a smaller last one). Defaults to True.

    Raises:
        AssertionError: If a training objective is not evaluated in the
            training phase.
        ValueError: If a graph has constraints for a phase in which its data
            nodes provide no data.

    Attributes:
        graphs (list of Graph): All graphs of this trainer.
        all_nodes (NodeSet): All nodes of all graphs.
        training_objectives (list of Constraint): The optimized constraints.
        training_constraints (NodeSet): The constraints evaluated in
            the training phase.
        validation_constraints (NodeSet): The constraints evaluated
            in the validation phase.
        train_graphs (set of Graph): The graphs evaluated in the training
            phase.
        validation_graphs (set of Graph): The graphs evaluated in the
            validation phase.
    """

    def __init__(
        self,
        optimization_phases: OptimizationPhase | list[OptimizationPhase],
        graphs: list[Graph],
        training_objectives: list[Constraint],
        callbacks: Callback | list[Callback] | None = None,
        validation_interval: int = 100,
        device: str | Device | DataParallel = cpu,
        save_path: str = "train_results",
        progress_bar: ProgressBarCallback | None = None,
        enable_logging=True,
        log_interval=100,
        compile: bool | Compilation = True,
    ):
        if callbacks is None:
            callbacks = []
        if isinstance(callbacks, Callback):
            callbacks = [callbacks]
        # Duplicate names are made unique by _make_constraint_names_unique()
        # below, once all constraints are known.
        for train_obj in training_objectives:
            assert train_obj.evaluated_in_mode in [
                EvaluationPhase.TRAIN,
                EvaluationPhase.ALWAYS,
            ], f"Train objective {train_obj.name} is in mode \
                {train_obj.evaluated_in_mode}."

        # First find all nodes from all graphs (without duplicates)
        self.graphs = graphs
        self.all_nodes = NodeSet(node for graph in graphs for node in graph.nodes)

        # For all constraints check if they belong to some graph and order them
        self.training_objectives = training_objectives
        self.training_constraints = NodeSet(training_objectives)
        self.train_graphs = self._find_training_graphs(training_objectives)

        # Now also find all other constraints inside the graphs and
        # register them as validation constraints.
        self.validation_graphs = set[Graph]()
        self.validation_constraints = NodeSet()
        self._find_all_constraints()
        self._make_constraint_names_unique()

        self.compile = compile
        # The training losses are the trainer's training step (made at the
        # start of training); validation is a callback.
        if len(self.validation_constraints) > 0:
            validation_callback = GraphEvalCallback(
                self.validation_graphs,
                EvaluationPhase.VALIDATION,
                self.validation_constraints,
                evaluation_interval=validation_interval,
                compiled=Compilation.of(compile) is not Compilation.NONE,
            )
            callbacks.append(validation_callback)

        super().__init__(
            optimization_phases=optimization_phases,
            callbacks=callbacks,
            hyperparameters=self.collect_graph_hyperparameters(),
            device=device,
            save_path=save_path,
            progress_bar=progress_bar,
            enable_logging=enable_logging,
            log_interval=log_interval,
        )

    def _find_all_constraints(self):
        for graph in self.graphs:
            constraint_list: list[Constraint] = []

            constraint_modes: dict[EvaluationPhase, bool] = {
                EvaluationPhase.TRAIN: False,
                EvaluationPhase.VALIDATION: False,
                EvaluationPhase.TEST: False,
                EvaluationPhase.ALWAYS: False,
                EvaluationPhase.NEVER: False,
            }
            data_modes: dict[EvaluationPhase, bool] = {
                EvaluationPhase.TRAIN: True,
                EvaluationPhase.VALIDATION: True,
                EvaluationPhase.TEST: True,
                EvaluationPhase.ALWAYS: True,
            }

            for node in graph.nodes:
                if isinstance(node, Constraint):
                    constraint_modes[node.evaluated_in_mode] = True
                    constraint_list.append(node)
                if isinstance(node, DataNode):
                    for mode, active in data_modes.items():
                        data_modes[mode] = active & node.provides_data_in_phase(mode)

            if data_modes[EvaluationPhase.ALWAYS]:
                # We have data for all phases, so we can evaluate all constraints in
                # all phases
                pass
            else:
                # We need to check that for each constraint, we have data in the
                # corresponding phase, otherwise we cannot evaluate this
                # constraint at all and need to raise an error.
                phases = [
                    EvaluationPhase.TRAIN,
                    EvaluationPhase.VALIDATION,
                    EvaluationPhase.TEST,
                ]
                for eval_phase in phases:
                    if constraint_modes[eval_phase] and not data_modes[eval_phase]:
                        raise ValueError(f"The graph {graph} does not \
                            provide data for evaluation phase {eval_phase}, \
                            but there are constraints in this graph that are \
                            evaluated in this phase.")

            self._register_constraints(graph, constraint_list, data_modes)

    def _register_constraints(
        self,
        graph: Graph,
        constraint_list: list[Constraint],
        data_modes: dict[EvaluationPhase, bool],
    ):
        for con in constraint_list:
            phase = con.evaluated_in_mode

            add_train = False
            add_val = False

            if phase == EvaluationPhase.ALWAYS:
                if data_modes[EvaluationPhase.ALWAYS]:
                    add_train = add_val = True
                else:
                    add_train = data_modes[EvaluationPhase.TRAIN]
                    add_val = data_modes[EvaluationPhase.VALIDATION]

            elif phase == EvaluationPhase.TRAIN:
                add_train = True

            elif phase == EvaluationPhase.VALIDATION:
                add_val = True

            if add_train:
                self.training_constraints.add(con)
                self.train_graphs.add(graph)

            if add_val:
                self.validation_constraints.add(con)
                self.validation_graphs.add(graph)

    def _make_constraint_names_unique(self):
        # Renames constraints sharing a name by appending an index ("PDE",
        # "PDE_2", ...), in the order of `training_objectives`, then of
        # creation (node_id).
        in_graphs = sorted(
            (n for graph in self.graphs for n in graph.nodes if isinstance(n, Constraint)),
            key=lambda n: n.node_id,
        )
        ordered: list[Constraint] = []
        for constraint in [*self.training_objectives, *in_graphs]:
            if not any(constraint is c for c in ordered):
                ordered.append(constraint)
        taken: set[str] = set()
        for constraint in ordered:
            name, index = constraint.name, 2
            while name in taken:
                name, index = f"{constraint.name}_{index}", index + 1
            constraint.name = name
            taken.add(name)

    def _find_training_graphs(self, constraints: list[Constraint]) -> set[Graph]:
        found_constraints = set()
        graph_set = set[Graph]()
        for graph in self.graphs:
            for constraint_node in graph.nodes:
                if constraint_node not in constraints:
                    continue

                found_constraints.add(constraint_node)
                graph_set.add(graph)

        # Check for missing constraints
        missing = set(constraints) - found_constraints
        if missing:
            warnings.warn(
                f"The Trainer has no graphs containing constraints {missing}",
                RuntimeWarning,
            )
        return graph_set

    def check_tuning_constraints_exist(self, constraints: list[Constraint]):
        """Check that the constraints are evaluated by this trainer.

        Args:
            constraints: The constraints to check.

        Raises:
            AssertionError: If a constraint is neither a training nor a
                validation constraint.
        """
        for c in constraints:
            assert (
                c in self.validation_constraints or c in self.training_constraints
            ), f"Constraint {c} is not part of the training or validation constraints \
                  of this trainer."

    def collect_graph_hyperparameters(self) -> set[HyperParameter]:
        """Collect the hyperparameters of all nodes.

        Returns:
            set of HyperParameter: The hyperparameters of all nodes of all
                graphs.
        """
        hyperparameter_set = set[HyperParameter]()
        for node in self.all_nodes:
            node_params = node.hyperparameters
            for hp in node_params:
                hyperparameter_set.add(hp)
        return hyperparameter_set

    def set_hyperparameter(self, param_dict: dict) -> None:
        """Update hyperparameter values from a dictionary; a node whose
        hyperparameters change is built again at its next setup.

        Args:
            param_dict (dict[str, Any]): Mapping of hyperparameter names to new
                values.

        Raises:
            ValueError: If a name does not tell which hyperparameter is
                meant (see :meth:`hyperparameter_named`).
        """
        super().set_hyperparameter(param_dict)
        # by id, since == builds a condition
        given = {id(self.hyperparameter_named(name)) for name in param_dict}
        for node in _nodes_inside(self.all_nodes):
            changed = any(id(hp) in given for hp in node.hyperparameters)
            if changed and node.state != NodeState.FIXED:
                node.set_state(NodeState.UNINITIALIZED)

    def run(self, show_progress=True):
        """Train. Placed over several ranks but called in one process, the
        trainer starts its ranks (:func:`~qewton.backends.parallel.run_on_ranks`),
        each trains a copy of it, and this trainer then takes the
        parameters, states and train state of rank 0 (its graphs on the
        first device of the placement) and the results of its callbacks
        (:meth:`~qewton.optim.trainer.callbacks.base_callback.Callback.result`).

        Args:
            show_progress (bool): Whether the progress bar is shown.
        """
        if self.device.world > 1:
            backend = self.train_state.backend = self._backend_of_parameter_nodes()
            if self.device.world > backend.parallel.world():
                self.drop_progress_bar(show_progress)
                results = run_on_ranks(_trained_on_rank, list(self.device.devices), backend, args=(self, show_progress))
                self._take_training(*results[0])
                return
        super().run(show_progress)

    def _backend_of_parameter_nodes(self):
        """The backend of the parameters it trains, whose ranks train them
        (its `parallel` part).

        Raises:
            ValueError: If its parameters are of several backends or none.
        """
        backends = _parameter_backends(self.all_nodes)
        if len(backends) != 1:
            names = ", ".join(sorted(backend.__name__ for backend in backends)) or "no backend"
            raise ValueError(
                f"The parameters to train are of {names}; a trainer trains parameters of one "
                "backend (move them there, `Graph.to(backend=...)`)."
            )
        return backends.pop()

    def on_training_start(self):
        """Prepare the graphs for training.

        Sets up all graphs, places them (moves all nodes to the training
        device) and registers the trainable parameters of all nodes. Placed
        over several ranks, every rank starts from the parameters of rank 0.

        Raises:
            ValueError: If no node has trainable parameters.
        """
        parameters = self._prepared(self.device)
        if self.device.world > 1:
            backend = next(iter(parameters)).node.backend
            parameters.assign([_trainable(backend, backend.parallel.broadcast(value, 0)) for value in parameters.values()])
        self.training_step = GraphTrainingStep(
            [graph for graph in self.graphs if graph in self.train_graphs],
            list(self.training_constraints),
            parameters,
            self.state_nodes,
            backend=next(iter(parameters)).node.backend,
            device=self.device.local_device,
            compile=self.compile,
        )
        if self.train_state.is_main_process:
            self._warn_of_partial_validation()

        return super().on_training_start()

    def _warn_of_partial_validation(self) -> None:
        """Warn of data nodes whose validation samples do not fit into one
        batch: a validation evaluates one batch of them."""
        nodes = {node for graph in self.validation_graphs for node in _nodes_inside(graph.nodes)}
        for node in sorted(nodes, key=lambda node: node.node_id):
            if isinstance(node, DataNode) and node.validation_batches > 1:
                warnings.warn(
                    f"A validation evaluates one batch of {node.name}, not all of its "
                    f"{node.validation_batches} validation batches, so the validation loss "
                    "changes with the batch. A `validation_batch_size` of the number of "
                    "validation samples evaluates all of them.",
                    RuntimeWarning,
                )

    def _prepared(self, placement):
        """The trainable parameters of all nodes, after setting up the graphs
        and placing them on `placement`; also collects the state nodes."""
        device = placement.local_device
        # placed before setup, so what the setup makes (fitted data, drawn
        # parameters) is made on the device
        for node in self.all_nodes:
            node.to(device)
        for graph in self.graphs:
            graph.setup()
        for graph in self.graphs:
            graph.to(placement)

        # Now also collect all trainable parameters inside the graph
        parameters = None
        for node in self.all_nodes:
            node_params = node.trainable_parameters
            if parameters is None:
                parameters = node_params
            elif not node_params.empty:
                parameters = parameters.combine(node_params)
        if parameters is None:
            raise ValueError("Did not find any trainable parameters in this setup!")
        self.set_trainable_parameters(parameters=parameters)
        self.collect_state_nodes(self.all_nodes)
        return parameters

    def _training(self) -> tuple:
        """What a rank's training has reached: its parameter values and
        state values (on the CPU), its train state and the results of its
        callbacks."""
        backend = self.train_state.backend
        # as data: the trainer that takes them makes them its parameters
        on_cpu = lambda values: backend.transfer.start([backend.grad.constant(v) for v in values], cpu).result()  # noqa: E731
        state = self.train_state
        state.losses = state.detach_data(state.losses)
        results = [callback.result() for callback in self.callbacks]
        return on_cpu(self.trainable_parameters.values()), on_cpu([node.value for node in self.state_nodes]), state, results

    def _take_training(self, parameters: list, states: list, state, results: list) -> None:
        """Take the training of a rank (see `_training`): the graphs are
        set up on the first device of the placement and hold its values."""
        device = self.device.devices[0]
        backend = self.train_state.backend
        trainable = self._prepared(device)
        on_device = lambda values: backend.transfer.start(values, device).result()  # noqa: E731
        trainable.assign([_trainable(backend, value) for value in on_device(parameters)])
        for node, value in zip(self.state_nodes, on_device(states), strict=True):
            node.assign(value)
        self.train_state = state
        for callback, result in zip(self.callbacks, results, strict=True):
            callback.take_result(result)

    def populate_state_dict(self):
        """Register the loss names of all training and validation
        constraints in the train state, so the expected values are known
        at the start of training."""
        constraints_list = [self.training_constraints, self.validation_constraints]
        evaluation_phases = [
            EvaluationPhase.TRAIN,
            EvaluationPhase.VALIDATION,
        ]
        for constraints, eval_phase in zip(constraints_list, evaluation_phases):
            for constraint in constraints:
                self.train_state.losses[eval_phase][constraint.name] = None


def _parameter_backends(nodes) -> set:
    """The backends of the ParameterNodes among `nodes` and inside them."""
    from qewton.algorithms.building_blocks.parameters import ParameterNode

    return {node.backend for node in _nodes_inside(nodes) if isinstance(node, ParameterNode)}


def _nodes_inside(nodes) -> list[Node]:
    """`nodes` and every node inside their GraphNodes, at any depth."""
    from qewton.graphs.control_nodes.graph_node import GraphNode

    found, todo = [], list(nodes)
    while todo:
        node = todo.pop()
        found.append(node)
        if isinstance(node, GraphNode):
            todo.extend(node.inner_graph.nodes)
    return found
