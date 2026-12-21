"""Measuring a training for each combination of hyperparameter values:
`sweep_training`."""

from __future__ import annotations

import gc
import logging
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from qewton.analyzers.analyze import combinations, is_out_of_memory
from qewton.analyzers.callbacks import MeasuringCallback
from qewton.analyzers.report import Environment, ResourceReport
from qewton.optim.parameters.hyperparameter_base import HyperParameter
from qewton.optim.trainer.base_trainer import Trainer

logger = logging.getLogger(__name__)


def sweep_training(trainer: Trainer, grid: Mapping[HyperParameter | str, Sequence[Any]], *,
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
        grid: The values of each hyperparameter, by the hyperparameter or
            its name, e.g. ``{loader.batch_size: [256, 1024], "lr": [1e-3,
            1e-4]}``; every combination is trained, the last varying
            fastest. The names are columns of the tables.
        label: The name of the sweep in the report.

    Raises:
        ValueError: If a name is none or several of the trainer's
            hyperparameters (name them apart, as for tuning), or a
            hyperparameter is in `grid` twice.
    """
    names = [_hyperparameter_name(trainer, key) for key in grid]
    if len(set(names)) < len(names):
        raise ValueError(f"A hyperparameter is swept twice: {names}.")
    named = dict(zip(names, grid.values()))
    if not any(isinstance(callback, MeasuringCallback) for callback in trainer.callbacks):
        raise ValueError("The trainer measures nothing: give it measuring callbacks, e.g. TrainingTimeCallback.")
    tables: dict[str, list[dict[str, Any]]] = {}
    environment, out_of_memory = None, []
    for values in combinations(named):
        local = deepcopy(trainer)
        try:
            local.set_hyperparameter(values)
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


def _hyperparameter_name(trainer: Trainer, key: HyperParameter | str) -> str:
    """The name of `key` among the hyperparameters of `trainer`."""
    name = key.name if isinstance(key, HyperParameter) else key
    found = [hyperparameter for hyperparameter in trainer.hyperparameters if hyperparameter.name == name]
    if len(found) != 1:
        known = ", ".join(sorted(h.name for h in trainer.hyperparameters)) or "none"
        problem = "none" if not found else "several"
        raise ValueError(f"The name {name!r} is {problem} of the trainer's hyperparameters ({known}); "
                         "give each swept hyperparameter a name of its own.")
    return name
