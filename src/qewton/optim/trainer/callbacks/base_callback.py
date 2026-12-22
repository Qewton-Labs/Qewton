from qewton.optim.trainer.training_controllers import TrainerState


class Callback:
    """
    Base class for callbacks. Override the hooks you need.

    Args:
        priority (int, optional): Priority of this callback. Defaults to 0.
            If multiple callbacks are called at the same time, they will be
            ordered accordingly to their priority.
    """

    def __init__(self, priority=0) -> None:
        self.priority = priority

    def add_callback_info_to_state(self, state: TrainerState):
        """Adds this callback to the state."""
        pass

    @property
    def saves_data(self) -> bool:
        return False

    def on_training_start(self, state: TrainerState):
        pass

    def on_optimization_phases_start(self, state: TrainerState):
        pass

    def training_step(self, phase_idx: int, state: TrainerState):
        pass

    def on_train_step_end(self, state: TrainerState):
        pass

    def on_optimization_phases_end(self, state: TrainerState):
        pass

    def on_training_end(self, state: TrainerState):
        pass

    def result(self):
        """What the callback reached in a training, for the trainer that
        started the training in other processes (the ranks of a training
        placed over several devices) and takes it (:meth:`take_result`);
        None by default."""
        return None

    def take_result(self, result) -> None:
        """Take `result` of the same callback of a training run in another
        process (see :meth:`result`); nothing by default."""
