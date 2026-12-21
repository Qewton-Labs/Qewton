import importlib.util

from qewton.backends.optim import Compilation

from .training_controllers import OptimizationPhase, TrainerState
from .base_trainer import Trainer
from .graph_trainer import GraphBasedTrainer
from .function_trainer import FunctionBasedTrainer
from .history import loss_history_plot

from .callbacks.base_callback import Callback
from .callbacks.training_callbacks import (
    GraphEvalCallback,
    FunctionEvalCallback,
    CacheDataCallback,
)
from .callbacks.progressbar_callback import ProgressBarCallback
from .callbacks.log_callback import CSVLogger, LogCallback, TensorboardLogger
from .callbacks.stoper_callback import NaNStoppingCallback
from .callbacks.save_callback import SaveBestModelCallback

from .optimizers.optimizers import Optimizer, Adam, SGD, LBFGS
from .optimizers.schedulers import LR_Scheduler, StepLR, ExponentialLR, CosineAnnealingLR
