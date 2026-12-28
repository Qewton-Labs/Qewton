"""Measuring a training for each combination of hyperparameter values:
`sweep_training`."""

from __future__ import annotations

import gc
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from qewton.analyzers.analyze import combinations, is_out_of_memory
from qewton.analyzers.callbacks import MeasuringCallback
from qewton.analyzers.report import Environment, ResourceReport
from qewton.optim.names import unique_names
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.trainer.base_trainer import Trainer

logger = logging.getLogger(__name__)


def sweep_training(trainer: Trainer, grid: Mapping[HyperParameter, Sequence[Any]], *,
                   label: str = "") -> ResourceReport:
    """Trains a copy of `trainer` for each combination of hyperparameter
    values of `grid` and joins the reports of its measuring callbacks
    (e.g. `TrainingTimeCallback`, `TraceCallback`); `trainer` itself is not
    run. A combination running out of device memory is named in the
    report (`out_of_memory`); the sweep goes on.

    Args:
        trainer: The training, with the measuring callbacks and the
            hyperparameters (e.g. the batch size of a `DataLoader`, the
            width of a model, the learning rate of a phase).
        grid: The values of each hyperparameter, by the hyperparameter
            itself, e.g. ``{batch_size: [256, 1024], phase.lr: [1e-3,
            1e-4]}``; every combination is trained, the last varying
            fastest. Their names are columns of the tables, with an index
            if several have one (``"Learning Rate_2"``).
        label: The name of the sweep in the report.

    Raises:
        ValueError: If one is not a hyperparameter of the trainer.
    """
    trainer.check_hyperparameters(grid)
    names = unique_names(hyperparameter.name for hyperparameter in grid)
    if not any(isinstance(callback, MeasuringCallback) for callback in trainer.callbacks):
        raise ValueError("The trainer measures nothing: give it measuring callbacks, e.g. TrainingTimeCallback.")
    tables: dict[str, list[dict[str, Any]]] = {}
    environment, out_of_memory = None, []
    for values in combinations(dict(zip(names, grid.values()))):
        local = trainer.copied_with(dict(zip(grid, values.values())))
        try:
            local.run(show_progress=False)
        except Exception as error:  # noqa: BLE001 - only running out of memory is a result
            if not is_out_of_memory(error):
                raise
            logger.warning("The sweep %r ran out of device memory at %s.", label, values)
            out_of_memory.append(values)
            continue
        finally:
            local.cleanup_function()()
        for callback in local.callbacks:
            if isinstance(callback, MeasuringCallback) and callback.report is not None:
                environment = environment or callback.report.environment
                for name, rows in callback.report.tables.items():
                    tables.setdefault(name, []).extend(values | row for row in rows)
        del local
        gc.collect()
    if environment is None:
        environment = Environment.of(None, trainer.device)
    return ResourceReport(label, environment, tables, None, tuple(names), out_of_memory)
