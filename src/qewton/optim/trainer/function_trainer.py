from typing import Any, Callable

from qewton.config.devices import Device
from qewton.optim.trainer.base_trainer import Trainer
from qewton.optim.trainer.training_controllers import TrainerState
from qewton.optim.trainer.callbacks.base_callback import Callback
from qewton.optim.trainer.callbacks.training_callbacks import FunctionEvalCallback
from qewton.optim.trainer.callbacks.progressbar_callback import ProgressBarCallback
from qewton.optim.trainer.training_controllers import OptimizationPhase
from qewton.optim.trainer.training_step import FunctionTrainingStep
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.base import EvaluationPhase
from qewton.graphs.nodes import Node


class FunctionBasedTrainer(Trainer):
    """A trainer that evaluates user defined functions to train a model.

    Args:
        optimization_phases (OptimizationPhase | list[OptimizationPhase]):
            One or more optimization phases defining the training workflow.
        training_functions (list[Callable[[int, TrainerState], Any]]): A list
            of functions that should be evaluated during training. They should
            get the current iteration index and train state as an input and return
            exactly one value (the loss)
        model_nodes (list[Node]): List of all models that should be trained
            by this trainer; set to the mode of the phase (`TRAIN` or
            `VALIDATION`) before its functions are evaluated.
        hyperparameters (set[HyperParameter] | None, optional): All HyperParameters
            that appear in the problem. Defaults to None.
        validation_functions (list[Callable[[int, TrainerState], Any]] | None, optional):
            Additional functions that are used to validate the trainings results.
            Defaults to None.
        callbacks (Callback | list[Callback] | None, optional): Additional
            callbacks that should be applied. Defaults to None.
        validation_interval (int, optional): The interval for validation.
            Defaults to 100.
        device (str | Device | None): The device the nodes are placed on to train,
            e.g. "cpu" or "cuda"; None (default) keeps them where they are placed.
        save_path (str): Directory or file path where training results are stored.
        progress_bar (ProgressBarCallback | None, optional): Optional progress bar
            callback instance. If omitted, a default ProgressBarCallback is added.
        enable_logging (bool): Whether training logs should be recorded.
        log_interval (int): Interval in iterations for logging output.
    """

    def __init__(
        self,
        optimization_phases: OptimizationPhase | list[OptimizationPhase],
        training_functions: list[Callable[[int, TrainerState], Any]],
        model_nodes: list[Node],
        hyperparameters: set[HyperParameter] | None = None,
        validation_functions: list[Callable[[int, TrainerState], Any]] | None = None,
        validation_interval: int = 100,
        callbacks: Callback | list[Callback] | None = None,
        device: str | Device | None = None,
        save_path: str = "train_results",
        enable_logging=True,
        log_interval=100,
        progress_bar: ProgressBarCallback | None = None,
    ) -> None:
        if hyperparameters is None:
            hyperparameters = set[HyperParameter]()
        if callbacks is None:
            callbacks = []
        elif isinstance(callbacks, Callback):
            callbacks = [callbacks]

        self.model_nodes = model_nodes
        self.training_functions = training_functions
        if validation_functions is None:
            validation_functions = []
        self.validation_functions = validation_functions
        self.tuning_functions = self.validation_functions

        # The training functions are evaluated by the trainer's training
        # step (made at the start of training); validation is a callback.
        if self.validation_functions:
            callbacks.append(
                FunctionEvalCallback(
                    self.validation_functions,
                    EvaluationPhase.VALIDATION,
                    evaluation_interval=validation_interval,
                    nodes=model_nodes,
                )
            )

        super().__init__(
            optimization_phases=optimization_phases,
            callbacks=callbacks,
            hyperparameters=hyperparameters,
            device=device,
            save_path=save_path,
            progress_bar=progress_bar,
            enable_logging=enable_logging,
            log_interval=log_interval,
        )

    def on_training_start(self):
        # setup all graphs
        for node in self.model_nodes:
            if self.device is not None:
                node.to(self.device)  # placed first, so what the setup makes is made there
            node.setup()
        # Now also collect all trainable parameters inside the graph
        parameters = None
        for node in self.model_nodes:
            node_params = node.trainable_parameters
            if parameters is None:
                parameters = node_params
            elif not node_params.empty:
                parameters = parameters.combine(node_params)
        if parameters is None:
            raise ValueError("Did not find any trainable parameters in this setup!")
        self.set_trainable_parameters(parameters=parameters)
        self.collect_state_nodes(self.model_nodes)
        self.training_step = FunctionTrainingStep(
            self.training_functions,
            self.model_nodes,
            parameters,
            self.state_nodes,
        )

        return super().on_training_start()

    def populate_state_dict(self):
        """Collect all relevant loss and metric names into the state dict, to
        know at the start of training which values are to be expected."""
        constraints_list = [
            self.training_functions,
            self.validation_functions,
            self.tuning_functions,
        ]
        evaluation_phases = [EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION]
        for constraints, eval_phase in zip(constraints_list, evaluation_phases):
            for constraint in constraints:
                self.train_state.losses[eval_phase][constraint.__name__] = None

    def check_tuning_constraints_exist(
        self, constraints: list[Callable[[int, TrainerState], Any]]
    ):
        for c in constraints:
            assert (
                c in self.training_functions or c in self.validation_functions
            ), f"Constraint {c} is not part of the training or validation constraints \
                  of this trainer."
