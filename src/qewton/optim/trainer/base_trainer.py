"""
Base trainer implementation for optimization workflows.

This module defines the Trainer class, which controls the execution of one
or multiple optimization phases, manages callbacks, handles hyperparameters,
and tracks training state.

The main training is controlled via callbacks.
"""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any, Callable

from qewton.backends.profile import Component, Scope
from qewton.optim.base import EvaluationPhase
from qewton.optim.trainer.callbacks.base_callback import Callback
from qewton.optim.trainer.history import loss_history_plot
from qewton.optim.trainer.callbacks.progressbar_callback import ProgressBarCallback
from qewton.optim.trainer.training_controllers import OptimizationPhase, TrainerState
from qewton.optim.trainer.training_step import TrainingStep
from qewton.optim.parameters.trainable_parameters import _TrainableParameterBase
from qewton.optim.parameters.hyperparameter_base import HyperParameter, hyperparameters_in
from qewton.config.devices import Device, cpu, device_named


###############################
# TODO: Add parallelization?
#
# TODO: Add stop and restart training
#
# TODO: Maybe split callbacks cleanly into training/validation/etc.
###############################
class Trainer:
    """Coordinator for optimization training runs.

    A Trainer manages a sequence of optimization phases, configures callbacks,
    applies hyperparameters, and advances the training loop. The training
    lifecycle is exposed through hooks that invoke registered callbacks at
    key events.

    Args:
        optimization_phases (OptimizationPhase | list[OptimizationPhase]):
            One or more optimization phases defining the training workflow.
        callbacks (Callback | list[Callback]): One or more callback objects
            used to receive training events.
        hyperparameters (Iterable[HyperParameter]): The global hyperparameters
            used during training. Results list them in this order.
        device (str): Target device string for training, e.g. "cpu" or "cuda".
        save_path (str): Directory or file path where training results are stored.
        progress_bar (ProgressBarCallback | None, optional): Optional progress bar
            callback instance. If omitted, a default ProgressBarCallback is added.
        enable_logging (bool): Whether training logs should be recorded.
        log_interval (int): Interval in iterations for logging output.
    """

    def __init__(
        self,
        optimization_phases: OptimizationPhase | list[OptimizationPhase],
        callbacks: Callback | list[Callback],
        hyperparameters: Iterable[HyperParameter],
        device: str | Device = cpu,
        save_path: str = "train_results",
        progress_bar: ProgressBarCallback | None = None,
        enable_logging=True,
        log_interval=100,
    ) -> None:
        if isinstance(optimization_phases, OptimizationPhase):
            optimization_phases = [optimization_phases]
        if isinstance(callbacks, Callback):
            callbacks = [callbacks]
        if progress_bar is None:
            progress_bar = ProgressBarCallback()
        self.optimization_phases = optimization_phases
        self.trainable_parameters: _TrainableParameterBase
        #: The StateNodes the training runs change (see :meth:`collect_state_nodes`).
        self.state_nodes: list = []
        #: The training step (its losses), made by the subclass at the start
        #: of training (see :meth:`on_training_start`).
        self.training_step: TrainingStep
        callbacks.append(progress_bar)  # add progress bar by default
        self.callbacks = sorted(callbacks, key=lambda cb: cb.priority)

        #: Every hyperparameter once, those of the phases last.
        self.hyperparameters = hyperparameters_in(
            [
                *hyperparameters,
                *(hp for phase in self.optimization_phases for hp in phase.get_hyperparameter()),
            ]
        )

        self.set_device(device)
        self.train_state = TrainerState(save_path, enable_logging=enable_logging, log_interval=log_interval)
        for cb in self.callbacks:
            cb.add_callback_info_to_state(self.train_state)

    def set_trainable_parameters(self, parameters: _TrainableParameterBase):
        """Attach the trainable parameter container used by optimization phases.

        Args:
            parameters (_TrainableParameterBase): Container holding the
                parameters to update during training.
        """
        self.trainable_parameters = parameters

    def collect_state_nodes(self, nodes) -> None:
        """Remember the StateNodes of `nodes` (at any depth), which the
        optimization steps bind and assign like the parameters."""
        found: list = []
        for node in nodes:
            found.extend(n for n in node.state_nodes if n not in found)
        self.state_nodes = found

    def plot_history(self, phase: EvaluationPhase = EvaluationPhase.TRAIN):
        """The losses recorded so far, as a plot (see
        :func:`~qewton.optim.trainer.history.loss_history_plot`); recorded
        only with ``enable_logging``, every ``log_interval`` iterations.

        Example:
            >>> Figure(trainer.plot_history()).show()
        """
        return loss_history_plot(self.train_state.history, phase)

    def run(self, show_progress=True):
        """Execute the full training loop across all configured phases.

        Each optimization phase is initialized, stepped through for its
        configured number of iterations, and cleaned up. Registered callbacks
        are invoked at lifecycle events.

        Args:
            show_progress (bool): If False, remove progress bar callbacks before
                starting training.
        """
        self.drop_progress_bar(show_progress)
        self.on_training_start()

        # Go through all training stages:
        for phase in self.optimization_phases:
            self.train_state.current_optimization_phase = phase
            self.train_state.stop_stage = False
            phase.setup_optimizer(self)  # build the optimizer

            self.on_optimization_phases_start()

            # Run iterations inside the stage
            for local_idx in range(phase.max_iterations.current_value):
                self.on_training_step(local_idx)
                phase.do_optimization_step(
                    self.training_step, local_idx, self.train_state
                )
                self.on_training_step_end()

                # Check if training stage should be stopped
                if self.train_state.stop_stage:
                    break

            self.on_optimization_phases_end()

            # Check if training should be stopped completely
            if self.train_state.stop_training:
                break

        self.on_training_end()

    def drop_progress_bar(self, show_progress: bool) -> None:
        """Remove the progress bar callbacks unless `show_progress`."""
        if not show_progress:
            self.callbacks = [cb for cb in self.callbacks if not isinstance(cb, ProgressBarCallback)]

    def on_training_start(self):
        """Notify callbacks that training is starting and prepare the training state."""
        self.train_state.check_file_path(self.callbacks)
        self.train_state.start_training_timer()
        for cb in self.callbacks:
            cb.on_training_start(self.train_state)

    def on_optimization_phases_start(self):
        """Notify callbacks that a new optimization phase is beginning."""
        for cb in self.callbacks:
            cb.on_optimization_phases_start(self.train_state)

    def on_training_step(self, idx: int):
        """Notify the callbacks of a training iteration before its
        optimization step (e.g. a validation due at it).

        Args:
            idx (int): Local index of the current iteration within the current phase.
        """
        self.train_state.clear_data_dict()

        for index, cb in enumerate(self.callbacks):
            with self._callback_scope(cb, index):
                cb.training_step(idx, self.train_state)

    def on_training_step_end(self):
        """Finalize the current training iteration and update training state."""
        self.train_state.log_step()

        self.train_state.iteration += 1  # global iteration counter
        for index, cb in enumerate(self.callbacks):
            with self._callback_scope(cb, index):
                cb.on_train_step_end(self.train_state)

    def _callback_scope(self, callback: Callback, index: int):
        """The scope a callback runs in during a training step, labeled by
        its class and its place `index` among the callbacks
        (``TraceCallback#0``), which tells callbacks of one class apart."""
        backend = self.train_state.current_optimization_phase.backend
        label = f"{type(callback).__name__}#{index}"
        return backend.profile.host_scope(Scope(Component.CALLBACK, label))

    def on_optimization_phases_end(self):
        """Notify callbacks that the current optimization phase has finished."""
        for cb in self.callbacks:
            cb.on_optimization_phases_end(self.train_state)

    def on_training_end(self):
        """Notify callbacks that training has completed and stop timers."""
        for cb in self.callbacks:
            cb.on_training_end(self.train_state)

        if not self.train_state.stop_training:
            self.train_state.stop_training_timer("Training finished")

    def set_hyperparameter(self, values: Mapping[HyperParameter, Any]) -> None:
        """Set hyperparameters of this training, e.g.
        ``trainer.set_hyperparameter({phase.lr: 1e-3})``.

        Args:
            values: The new value of each hyperparameter, by the
                hyperparameter itself. A copy of the trainer holds copies of
                them, see :meth:`copied_with`.

        Raises:
            ValueError: If one is not a hyperparameter of this training.
        """
        self.check_hyperparameters(values)
        for parameter, value in values.items():
            parameter.set_value(value)

    def copied_with(self, values: Mapping[HyperParameter, Any]) -> "Trainer":
        """A copy of this trainer with hyperparameters set, e.g. for a trial.

        Args:
            values: The new value of each hyperparameter, by the
                hyperparameter of this trainer, which stays as it is; its
                copy in the copied trainer is set.
        """
        # copied together, so the copies are those the copied trainer holds
        copied, hyperparameters = deepcopy((self, list(values)))
        copied.set_hyperparameter(dict(zip(hyperparameters, values.values())))
        return copied

    def check_hyperparameters(self, hyperparameters: Iterable[HyperParameter]) -> None:
        """Check that `hyperparameters` are those of this training or some
        that these depend on.

        Raises:
            ValueError: If one is not.
        """
        known: dict[HyperParameter, None] = {}
        todo = list(self.hyperparameters)
        while todo:
            parameter = todo.pop()
            if parameter not in known:
                known[parameter] = None
                todo.extend(parameter.dependencies)
        for parameter in hyperparameters:
            if parameter not in known:
                given = parameter.name if isinstance(parameter, HyperParameter) else parameter
                names = ", ".join(repr(hp.name) for hp in self.hyperparameters) or "none"
                raise ValueError(
                    f"{given!r} is not a hyperparameter of this training. Give the hyperparameter "
                    "itself, e.g. `phase.lr`, not its name; a copy of a trainer has copies of "
                    f"them. This training has: {names}."
                )

    def set_device(self, device):
        """Set the target device for training: a device, its name (see
        :func:`~qewton.config.devices.device_named`) or a placement."""
        self.device = device_named(device) if isinstance(device, str) else device

    def reset_optimizers(self) -> None:
        """Start the optimizers of all phases anew at the next run (see
        :meth:`OptimizationPhase.reset`), as in the first run."""
        for phase in self.optimization_phases:
            phase.reset()

    def check_tuning_constraints_exist(self, constraints):
        """Stub for checking tuning constraints compatibility."""
        return False

    def phases_evaluating(self, constraint) -> list[EvaluationPhase]:
        """The phases this trainer records the loss of `constraint` in, the
        one to compare trainings by first.

        Raises:
            NotImplementedError: If the trainer has no constraints.
        """
        raise NotImplementedError(f"{type(self).__name__} has no constraints to tune by.")

    def populate_state_dict(self):
        """Collect relevant loss and metric names into the state dict.

        This method is intended to prepare the training state with the expected
        output names before training begins.
        """

    def cleanup_function(self) -> Callable[[], None]:
        """The function releasing the memory the backend keeps after the
        last optimization phase (e.g. called in the process of a trial)."""
        return self.optimization_phases[-1].cleanup_function()
