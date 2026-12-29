import os
import csv
from collections.abc import Collection
from pathlib import Path

from qewton.optim.trainer.callbacks.base_callback import Callback
from qewton.optim.trainer.training_controllers import TOTAL, TrainerState, loss_key
from qewton.optim.base import ALWAYS, EvaluationPhase, phases_of


class LogCallback(Callback):
    """Parent class for all logging callbacks. Only the main process writes
    (see :attr:`TrainerState.is_main_process`).

    Args:
        file_name (str, optional): The file where to save the logs to.
            Defaults to "training_logs".
        log_phase (EvaluationPhase | Collection[EvaluationPhase], optional): The
            phase, or phases, whose losses are logged. Defaults to `ALWAYS`,
            saving all data.
        log_interval (int, optional): How often to save the logs to disk.
            Defaults to -1, leading to saving whenever the trainer state
            is updating its internal logs.
        priority (int, optional): Priority of this callback. Defaults to -100.
    """

    def __init__(
        self,
        file_name: str = "training_logs",
        log_phase: EvaluationPhase | Collection[EvaluationPhase] = ALWAYS,
        log_interval=-1,
        priority=-100,
    ):
        super().__init__(priority)
        self.log_interval = log_interval
        self.file_name = file_name
        self.log_phase = phases_of(log_phase)

    @property
    def saves_data(self) -> bool:
        return True

    def on_training_start(self, state: TrainerState):
        if not state.enable_logging:
            raise RuntimeError(
                "Saving of train history, requires enable_logging=True in the trainer."
            )
        if self.log_interval <= 0:
            self.log_interval = state.log_interval
        if self.log_interval < state.log_interval and state.is_main_process:
            print("Note: A smaller log interval in the callback will save duplicate data \
                points. Increase the log interval of this callback or decrease the interval \
                of the trainer.")

    def on_train_step_end(self, state: TrainerState):
        if state.iteration % self.log_interval == 0:
            pass

    def flatten_log_dict(self, state: TrainerState) -> dict[str, float | None]:
        if len(state.history) == 0:
            return {}

        last_entry = state.history[-1]

        logs: dict[str, float | None] = {
            "iteration": last_entry.iteration,
        }
        for phase, losses in last_entry.losses.items():
            if phase not in self.log_phase:
                continue
            for name, value in losses.items():
                logs[loss_key(phase, name)] = value
        if EvaluationPhase.TRAIN in self.log_phase:
            logs[loss_key(EvaluationPhase.TRAIN, TOTAL)] = last_entry.total

        return logs


class CSVLogger(LogCallback):
    """Saves the log to a CSV file"""

    def __init__(
        self,
        file_name: str = "training_logs",
        log_phase: EvaluationPhase | Collection[EvaluationPhase] = ALWAYS,
        log_interval=-1,
        priority=-100,
    ):
        super().__init__(file_name, log_phase, log_interval, priority)
        self.path: Path
        self.header_written = False

    def on_training_start(self, state: TrainerState):
        super().on_training_start(state)

        filepath = os.path.join(state.save_path, self.file_name)
        self.path = Path(filepath)
        if self.path.suffix != ".csv":
            self.path = self.path.with_suffix(".csv")

        if state.is_main_process:
            os.makedirs(state.save_path, exist_ok=True)

    def on_train_step_end(self, state: TrainerState):
        if state.is_main_process and state.iteration % self.log_interval == 0:
            logs = self.flatten_log_dict(state)
            if len(logs) == 0:  # no logs found yet
                return

            write_header = not self.path.exists() or not self.header_written

            with open(self.path, "a", newline="", encoding="utf-8") as f:

                writer = csv.DictWriter(f, fieldnames=logs.keys())

                if write_header:
                    writer.writeheader()
                    self.header_written = True

                writer.writerow(logs)


class TensorboardLogger(LogCallback):
    """Writes the losses as TensorBoard event files, with any backend.

    Needs the `tensorboard` package (`pip install tensorboard`); view the
    logs with `tensorboard --logdir <save path>`.
    """

    def __init__(
        self,
        file_name: str = "training_logs",
        log_phase: EvaluationPhase | Collection[EvaluationPhase] = ALWAYS,
        log_interval=-1,
        priority=-100,
    ):
        super().__init__(file_name, log_phase, log_interval, priority)
        try:
            from tensorboard.summary import Writer
        except ImportError as error:
            raise ImportError(
                "The TensorboardLogger needs the tensorboard package: pip install tensorboard"
            ) from error
        self.writer_class = Writer
        self.tensorboard_writer: Writer | None = None

    def on_training_start(self, state: TrainerState):
        super().on_training_start(state)
        if state.is_main_process:
            filepath = os.path.join(state.save_path, self.file_name)
            self.tensorboard_writer = self.writer_class(filepath)

    def on_train_step_end(self, state: TrainerState):
        if self.tensorboard_writer is not None and state.iteration % self.log_interval == 0:

            logs = self.flatten_log_dict(state)
            if len(logs) == 0:  # no logs found yet
                return

            step = state.history[-1].iteration

            for key, value in logs.items():

                if key == "iteration":
                    continue

                self.tensorboard_writer.add_scalar(key, value, step=step)

    def on_training_end(self, state: TrainerState):
        super().on_training_end(state)
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.close()
            self.tensorboard_writer = None
