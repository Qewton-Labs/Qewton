from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable

from qewton.backends import resolve_backend
from qewton.backends.parallel import agreed
from qewton.backends.profile import Component, Scope
from qewton.constraints.base import ConstraintObjective
from qewton.optim.base import EvaluationPhase
from qewton.optim.parameters.hyperparameter_base import HyperParameter, hyperparameters_in
from qewton.optim.parameters.trainable_parameters import _TrainableParameterBase
from qewton.optim.trainer.optimizers.optimizers import Optimizer
from qewton.optim.trainer.optimizers.schedulers import LR_Scheduler
from qewton.optim.trainer.training_step import TrainingStep


@dataclass
class LogEntry:
    """A record of training metrics captured at a logging interval.

    Attributes:
        iteration (int): Global iteration index when the log entry was created.
        timestamp (float): Wall-clock time of the log entry.
        losses (dict[EvaluationPhase, dict[str, float | None]]): Snapshot of
            loss values for each evaluation phase, without weights.
        total (float | None): What the last training step minimized: the sum
            of the losses of the training objectives times their weights.
    """

    iteration: int
    timestamp: float
    losses: dict[EvaluationPhase, dict[str, float | None]]
    total: float | None = None


#: The name of what training minimizes in logs and plots.
TOTAL = "total"


def loss_key(phase: EvaluationPhase, name: str) -> str:
    """The name of the loss `name` of `phase` in logs and tables, e.g.
    ``"validation/mse"``."""
    return f"{phase.name.lower()}/{name}"


class TrainerState:
    """Shared state container for training progress and logging.

    TrainerState is passed to callbacks and optimization phases so they can
    inspect and update the current training status.

    In a training placed over several ranks every rank has its state; what
    acts outside the process (files, logs, the progress display) happens in
    the main process (rank 0) only, :attr:`is_main_process`.

    Args:
        save_path (str): Directory path used for saving callback output.
        enable_logging (bool, optional): Whether to record log history.
            Defaults to True.
        log_interval (int, optional): Number of iterations between log entries.
            Defaults to 100.
        backend (optional): The backend whose ranks train (its `parallel`
            part). Defaults to none: a training in one process.
    """

    def __init__(
        self, save_path, enable_logging: bool = True, log_interval: int = 100, backend=None
    ) -> None:
        self.backend = backend
        self.current_optimization_phase: OptimizationPhase
        self.iteration: int = 0

        self.losses: dict[EvaluationPhase, dict[str, float | None]] = {}
        for eval_phase in EvaluationPhase:
            self.losses[eval_phase] = {}
        #: What the last training step minimized; on the device until read.
        self.training_total: Any = None

        self.history: list[LogEntry] = []
        self.enable_logging = enable_logging
        self.log_interval = log_interval
        self.callback_info: dict[str, Any] = {}
        self.callback_objectives: dict[str, ConstraintObjective] = {}

        self.stop_stage: bool = False
        self._stop_training: bool = False

        self.save_path = save_path

        self.total_train_time = 0.0
        self.start_time = 0.0
        self.termination_reason = ""

    @property
    def total_train_loss(self) -> float:
        """What the last step minimized, the sum of the losses of the
        training objectives times their weights, as Python float (0 before
        the first step). It stays on the device during training; reading this waits
        for the step to finish, so read it only where needed (e.g. at a log
        interval)."""
        return 0.0 if self.training_total is None else _as_float(self.training_total)

    def start_training_timer(self):
        """Start the training duration timer."""
        self.start_time = time.time()

    def stop_training_timer(self, reason: str = ""):
        """Stop the timer and optionally record a termination reason.

        Args:
            reason (str): Reason for stopping training.
        """
        self.total_train_time += time.time() - self.start_time
        if self.termination_reason == "":
            self.termination_reason = reason
        self.stop_training = True

    @property
    def stop_training(self):
        """bool: Whether training should stop completely."""
        return self._stop_training

    @stop_training.setter
    def stop_training(self, stop):
        """Set the global training stop flag.

        Args:
            stop (bool): If True, training will stop and the current stage
                will also be marked to stop.
        """
        self._stop_training = stop
        if stop:
            self.stop_stage = stop

    def detach_data(self, data_dict) -> dict[EvaluationPhase, dict[str, float | None]]:
        """Convert backend tensor losses to plain Python scalars.

        Args:
            data_dict: Raw loss dictionary potentially containing tensor objects.

        Returns:
            dict[EvaluationPhase, dict[str, float | None]]: Detached loss values.
        """
        new_dict = {}
        for phase_name, phase_loss in data_dict.items():
            new_dict[phase_name] = {}
            for key, loss in phase_loss.items():
                new_dict[phase_name][key] = _as_float(loss)
        return new_dict

    def detach_losses(self) -> None:
        """Hold the losses as Python floats from now on, e.g. to send the
        state to another process."""
        self.losses = self.detach_data(self.losses)
        self.training_total = _as_float(self.training_total)

    def clear_data_dict(self):
        """Reset stored loss values of the training phase."""
        self.training_total = None
        for k in self.losses[EvaluationPhase.TRAIN]:
            self.losses[EvaluationPhase.TRAIN][k] = None

    def __getstate__(self):
        # The running phase holds the optimizer built in this process; a
        # state sent to another process carries what the training reached.
        state = self.__dict__.copy()
        state.pop("current_optimization_phase", None)
        return state

    @property
    def is_main_process(self) -> bool:
        """Whether this process acts outside: rank 0 of the backend's ranks,
        or the only process."""
        return self.backend is None or self.backend.parallel.rank() == 0

    def check_file_path(self, callbacks):
        """Validate the save path and create a unique directory when needed.

        The main process chooses the directory (the save path, or with the
        first free suffix ``_1``, ``_2``, ...) and creates it; every rank
        gets the same path.

        Args:
            callbacks (list[Callback]): Registered callbacks that may save data.
        """
        if not any(cb.saves_data for cb in callbacks):
            self.save_path = ""
            return

        counter = 0
        if self.is_main_process:
            while os.path.exists(self._suffixed(counter)):
                counter += 1
                time.sleep(0.25)  # Avoid race conditions in multi-process scenarios
        if self.backend is not None:
            counter = agreed(self.backend, counter)
        file_path = self._suffixed(counter)
        if self.is_main_process:
            os.makedirs(file_path, exist_ok=True)
        self.save_path = file_path

    def _suffixed(self, counter: int) -> str:
        """The save path with suffix `counter` (none for 0)."""
        return self.save_path if counter == 0 else f"{self.save_path}_{counter}"

    def log_step(self):
        """Append the current loss snapshot to history if logging is enabled."""
        if not self.enable_logging:
            return
        if self.iteration % self.log_interval != 0:
            return

        loss_dict = self.detach_data(self.losses)

        self.history.append(
            LogEntry(
                iteration=self.iteration,
                timestamp=time.time(),
                losses=loss_dict,
                total=_as_float(self.training_total),
            )
        )


class OptimizationPhase:
    """Encapsulates one phase of optimization, including optimizer and
    learning rate scheduling.

    OptimizationPhase manages optimizer setup, per-step execution, cleanup, and
    hyperparameter extraction for a single training stage.

    The optimizer and its schedule are built for the backend of the
    parameters when the phase starts (:attr:`backend`). The optimizer goes
    on where it stopped when the phase runs again (a second `Trainer.run`):
    its state (moments, L-BFGS history) and the steps of its schedule carry
    over, also to an optimizer of another backend after the parameters
    moved there (see :meth:`~qewton.graphs.graphs.Graph.to` and
    :meth:`~qewton.backends.optim.OptimBackend.state_of`). :meth:`reset`
    starts it anew.

    Args:
        optimizer (Optimizer): The optimizer, for every backend.
        lr (float | HyperParameter): Learning rate value or hyperparameter.
        max_iterations (int | HyperParameter): Iteration count or hyperparameter.
        optimizer_args (dict | None, optional): Additional optimizer kwargs.
            Defaults to None.
        lr_scheduler (Any, optional): Optional learning rate scheduler class or
            callable. Defaults to None.
        lr_scheduler_args (dict | None, optional): Arguments for the scheduler.
            Defaults to None.

    """

    def __init__(
        self,
        optimizer: Optimizer,
        lr: float | HyperParameter,
        max_iterations: int | HyperParameter,
        optimizer_args: dict | None = None,
        lr_scheduler: LR_Scheduler | None = None,
    ) -> None:
        self.optimizer: Optimizer = optimizer
        self.optimizer_obj: Any
        self.lr = HyperParameter.from_value(lr, "Learning Rate")
        self.max_iterations = HyperParameter.from_value(max_iterations, "Max Iterations")
        self.optimizer_args = optimizer_args if optimizer_args is not None else {}
        self.lr_scheduler = lr_scheduler
        #: The parameters it optimizes, set when the phase starts.
        self.parameters: _TrainableParameterBase | None = None
        self.state_nodes: list = []
        self.optimizer_obj = None
        self.lr_scheduler_obj = None
        #: The backend of the parameters, which made `optimizer_obj` and its
        #: schedule; None before the phase starts.
        self.backend = None

    def reset(self) -> None:
        """Start the optimizer anew when the phase runs next: without its
        state (moments, L-BFGS history) and with its schedule at the start,
        as in the first run."""
        self.optimizer_obj = None
        self.lr_scheduler_obj = None
        self.backend = None

    def get_hyperparameter(self) -> list[HyperParameter]:
        """Return the HyperParameter instances referenced by this phase.

        Returns:
            list[HyperParameter]: Hyperparameters used by this optimization
                phase, each once.
        """
        of_schedule = [] if self.lr_scheduler is None else self.lr_scheduler.hyper_parameters()
        return hyperparameters_in([*vars(self).values(), of_schedule])

    def setup_optimizer(self, trainer):
        """Build the backend optimizer object for this phase and the step
        function of the backend from it and the trainer's training step
        (see :meth:`~qewton.backends.optim.OptimBackend.step_function`).

        The optimizer goes on from the state of the previous run, unless
        the phase was reset (see the class).

        Args:
            trainer (Trainer): Trainer instance used to configure the optimizer.

        Raises:
            ValueError: If the parameters are tensors of several backends, or
                the state of the previous run does not fit the parameters
                (e.g. their sizes changed; `reset` the phase).
        """
        self.parameters = trainer.trainable_parameters
        self.state_nodes = trainer.state_nodes
        values = self.parameters.values()
        backend = backend_of_parameters(values)
        previous = None
        if self.optimizer_obj is not None:
            made_by = self.backend.optim
            steps = None if self.lr_scheduler_obj is None else made_by.schedule_steps(self.lr_scheduler_obj)
            previous = (made_by.state_of(self.optimizer_obj), steps)
        self.optimizer_obj = self.optimizer(backend, values, self.lr.value, **self.optimizer_args)
        self.lr_scheduler_obj = None
        if self.lr_scheduler is not None:
            self.lr_scheduler_obj = self.lr_scheduler.build_scheduler(backend, self.optimizer_obj)
        if previous is not None:
            state, steps = previous
            backend.optim.load_state(self.optimizer_obj, state, values)
            if steps is not None and self.lr_scheduler_obj is not None:
                backend.optim.set_schedule_steps(self.lr_scheduler_obj, steps)
        self.backend = backend
        self._earlier_compilations = 0
        self._make_step_function(trainer.training_step)

    def _make_step_function(self, training_step: TrainingStep) -> None:
        """The backend's step function of `training_step` (compiled at its
        first call), for its current layout."""
        self.step_function = self.backend.optim.step_function(
            self.optimizer_obj, training_step.losses, training_step.compilation
        )
        self._layout = training_step.layout

    @property
    def compilations(self) -> int:
        """How often the steps of this phase were compiled since its
        optimizer was set up (see
        :attr:`~qewton.backends.optim.StepFunction.compilations`), e.g. to
        tell the steps that compiled from the others."""
        return self._earlier_compilations + self.step_function.compilations

    def do_optimization_step(
        self, training_step: TrainingStep, step_idx: int, train_state: TrainerState
    ):
        """Execute one optimization step: the backend's step function gets
        the run inputs of `training_step` and differentiates its total loss as a
        function of the parameter values; the values after the step become
        the nodes' parameters, the states after it those of the StateNodes,
        and the losses those of the training phase in `train_state`.

        Args:
            training_step (TrainingStep): The losses of the step.
            step_idx (int): Index of the current step in this phase.
            train_state (TrainerState): Shared training state.
        """
        scope = self.backend.profile.scope
        with scope(Scope(Component.RUN_INPUTS)):
            inputs = training_step.inputs(train_state.iteration, step_idx, train_state)
        if training_step.layout != self._layout:  # e.g. a sampler serves a cache now
            self._earlier_compilations += self.step_function.compilations
            self._make_step_function(training_step)
        with scope(Scope(Component.STEP)):
            losses, values, states = self.step_function(
                self.parameters.values(), [node.value for node in self.state_nodes], inputs
            )
        with scope(Scope(Component.FINISH)):
            self.parameters.assign(values)
            for node, state in zip(self.state_nodes, states):
                node.assign(state)
            training_step.finish()
            # the losses stay on the device; they become floats where read
            train_state.losses[EvaluationPhase.TRAIN].update(losses.by_name)
            train_state.training_total = losses.total
        if self.lr_scheduler is not None:
            with scope(Scope(Component.SCHEDULER)):
                self.backend.optim.scheduler_step(self.lr_scheduler_obj)

    def cleanup_function(self) -> Callable[[], None]:
        """The function releasing the memory the backend keeps after this
        phase."""
        return self.backend.optim.cleanup


def _as_float(loss):
    """A loss as Python float (None stays None)."""
    if loss is None or isinstance(loss, (int, float)):
        return loss
    return float(resolve_backend(loss).to_numpy(loss))


def backend_of_parameters(values) -> type:
    """The backend whose tensors the parameter `values` are, which optimizes
    them.

    Raises:
        ValueError: If they are tensors of several backends.
    """
    backends = {resolve_backend(value) for value in values}
    if len(backends) != 1:
        names = ", ".join(sorted(backend.__name__ for backend in backends))
        raise ValueError(
            f"The parameters are tensors of {names}; one optimizer optimizes parameters "
            "of one backend (move them there, `Graph.to(backend=...)`)."
        )
    return backends.pop()
