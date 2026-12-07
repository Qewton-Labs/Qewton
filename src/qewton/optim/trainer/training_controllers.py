from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Callable
import time

from qewton.backends import resolve_backend
import os

from qewton.optim.trainer.optimizers.optimizers import Optimizer
from qewton.optim.trainer.optimizers.schedulers import LR_Scheduler
from qewton.constraints.base import ConstraintObjective
from qewton.optim.base import EvaluationPhase

from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.parameters.trainable_parameters import _TrainableParameterBase


@dataclass
class LogEntry:
    """A record of training metrics captured at a logging interval.

    Attributes:
        iteration (int): Global iteration index when the log entry was created.
        timestamp (float): Wall-clock time of the log entry.
        losses (dict[EvaluationPhase, dict[str, float | None]]): Snapshot of
            loss values for each evaluation phase.
    """

    iteration: int
    timestamp: float
    losses: dict[EvaluationPhase, dict[str, float | None]]


class TrainerState:
    """Shared state container for training progress and logging.

    TrainerState is passed to callbacks and optimization phases so they can
    inspect and update the current training status.

    Args:
        save_path (str): Directory path used for saving callback output.
        enable_logging (bool, optional): Whether to record log history.
            Defaults to True.
        log_interval (int, optional): Number of iterations between log entries.
            Defaults to 100.
    """

    def __init__(
        self, save_path, enable_logging: bool = True, log_interval: int = 100
    ) -> None:
        self.current_optimization_phase: OptimizationPhase
        self.iteration: int = 0

        self.total_train_loss: float = 0.0
        self.losses: dict[EvaluationPhase, dict[str, float | None]] = {}
        for eval_phase in EvaluationPhase:
            self.losses[eval_phase] = {}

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

    def clear_data_dict(self):
        """Reset stored loss values for all evaluation phases."""
        for k in self.losses[EvaluationPhase.TRAIN]:
            self.losses[EvaluationPhase.TRAIN][k] = None

    def check_file_path(self, callbacks):
        """Validate the save path and create a unique directory when needed.

        Args:
            callbacks (list[Callback]): Registered callbacks that may save data.
        """
        if not any(cb.saves_data for cb in callbacks):
            self.save_path = ""
            return

        file_path = self.save_path
        counter = 0
        while os.path.exists(file_path):
            counter += 1
            file_path = f"{self.save_path}_{counter}"
            time.sleep(0.25)  # Avoid race conditions in multi-process scenarios

        os.makedirs(file_path, exist_ok=True)
        self.save_path = file_path

    def log_step(self):
        """Append the current loss snapshot to history if logging is enabled."""
        if not self.enable_logging:
            return
        if self.iteration % self.log_interval != 0:
            return

        loss_dict = self.detach_data(self.losses)

        self.history.append(
            LogEntry(iteration=self.iteration, timestamp=time.time(), losses=loss_dict)
        )


class OptimizationPhase:
    """Encapsulates one phase of optimization, including optimizer and
    learning rate scheduling.

    OptimizationPhase manages optimizer setup, per-step execution, cleanup, and
    hyperparameter extraction for a single training stage.

    Args:
        optimizer (Optimizer): Optimizer wrapper defining the backend and params.
        lr (float | HyperParameter): Learning rate value or hyperparameter.
        max_iterations (int | HyperParameter): Iteration count or hyperparameter.
        optimizer_args (dict | None, optional): Additional optimizer kwargs.
            Defaults to None.
        lr_scheduler (Any, optional): Optional learning rate scheduler class or
            callable. Defaults to None.
        lr_scheduler_args (dict | None, optional): Arguments for the scheduler.
            Defaults to None.

    Raises:
        ValueError: If the optimizer backend is unsupported.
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
        self.parameters: _TrainableParameterBase
        self.state_nodes: list = []

    def get_hyperparameter(self) -> set[HyperParameter]:
        """Return the set of HyperParameter instances referenced by this phase.

        Returns:
            set[HyperParameter]: Hyperparameters used by this optimization phase.
        """
        hp_set = set[HyperParameter]()
        self._scan_for_hyperparameter(vars(self).values(), hp_set)
        if self.lr_scheduler is not None:
            hp_set.update(self.lr_scheduler.hyper_parameters())
        return hp_set

    def _scan_for_hyperparameter(self, value_collection, hp_set: set[HyperParameter]):
        """Recursively scan a collection for HyperParameter instances.

        Args:
            value_collection: Iterable of values to inspect.
            hp_set (set[HyperParameter]): Set to populate with discovered params.
        """
        for value in value_collection:
            if isinstance(value, HyperParameter):
                hp_set.add(value)
            elif isinstance(value, (list, tuple, set)):
                self._scan_for_hyperparameter(value, hp_set)
            elif isinstance(value, dict):
                self._scan_for_hyperparameter(value.values(), hp_set)

    def setup_optimizer(self, trainer):
        """Build and initialize the backend optimizer object for this phase.

        Args:
            trainer (Trainer): Trainer instance used to configure the optimizer.
        """
        self.parameters = trainer.trainable_parameters
        self.state_nodes = trainer.state_nodes
        self.optimizer_obj = self.optimizer(
            self.parameters.values(), self.lr.value, **self.optimizer_args
        )
        if self.lr_scheduler is not None:
            self.lr_scheduler_obj = self.lr_scheduler.build_scheduler(self.optimizer_obj)

    def do_optimization_step(
        self, eval_function: Callable, step_idx: int, train_state: TrainerState
    ):
        """Execute one optimization step: the backend differentiates the
        training losses as a function of the parameter values; the values
        after the step become the nodes' parameters, the states after it
        those of the StateNodes.

        Args:
            eval_function (Callable): Evaluates the training losses into
                `train_state.losses` (the trainer's training step).
            step_idx (int): Index of the current step in this phase.
            train_state (TrainerState): Shared training state.
        """

        def losses_of(values: list, states: list) -> tuple[dict[str, Any], list]:
            with self.parameters.bound(values), ExitStack() as bound_states:
                for node, state in zip(self.state_nodes, states):
                    bound_states.enter_context(node.bound_to(state))
                eval_function(step_idx)
                new_states = [node.value for node in self.state_nodes]
            losses = train_state.losses[EvaluationPhase.TRAIN]
            return {name: loss for name, loss in losses.items() if loss is not None}, new_states

        optim = self.optimizer.backend.optim
        losses, values, states = optim.optimization_step(
            self.optimizer_obj,
            self.parameters.values(),
            [node.value for node in self.state_nodes],
            losses_of,
        )
        self.parameters.assign(values)
        for node, state in zip(self.state_nodes, states):
            node.assign(state)
        # the step's losses, not those of a run inside the backend's
        # differentiation (JAX traces them)
        train_state.losses[EvaluationPhase.TRAIN].update(losses)
        train_state.total_train_loss = _as_float(sum(losses.values()))
        if self.lr_scheduler is not None:
            optim.scheduler_step(self.lr_scheduler_obj)

    def cleanup(self) -> Callable[[], None]:
        """The function releasing the memory the backend keeps after this
        phase."""
        return self.optimizer.backend.optim.cleanup


def _as_float(loss):
    """A loss as Python float (None stays None)."""
    if loss is None or isinstance(loss, (int, float)):
        return loss
    return float(resolve_backend(loss).to_numpy(loss))
