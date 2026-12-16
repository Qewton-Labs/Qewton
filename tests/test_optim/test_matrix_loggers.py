"""Test matrix of the logging callbacks: logger × backend.

A parameter is trained on a quadratic loss for a few steps with the logger
as callback; the logged losses are read back from the written files and
must be the losses of the trainer's history at the logged iterations.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS

from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.config import dtypes as qd
from qewton.optim import Adam, OptimizationPhase
from qewton.optim.trainer.callbacks.log_callback import CSVLogger, TensorboardLogger
from qewton.optim.trainer.function_trainer import FunctionBasedTrainer

STEPS = 6
INTERVAL = 2


def _read_csv(directory: Path) -> dict[int, float]:
    with open(directory / "training_logs.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    loss_key = next(key for key in rows[0] if key != "iteration")
    return {int(row["iteration"]): float(row[loss_key]) for row in rows}


def _read_tensorboard(directory: Path) -> dict[int, float]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(directory / "training_logs"))
    events.Reload()
    tag = events.Tags()["tensors"][0]
    return {event.step: float(np.asarray(event.tensor_proto.float_val)[0]) for event in events.Tensors(tag)}


#: name -> (logger, reader of the written losses by iteration)
LOGGERS: dict[str, tuple[Callable, Callable]] = {
    "csv": (lambda: CSVLogger(log_interval=INTERVAL), _read_csv),
    "tensorboard": (lambda: TensorboardLogger(log_interval=INTERVAL), _read_tensorboard),
}


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("logger", list(LOGGERS))
def test_logger_writes_the_losses(logger, backend, tmp_path):
    if logger == "tensorboard":
        pytest.importorskip("tensorboard")
    make_logger, read = LOGGERS[logger]
    node = ParameterNode((2,), initial_value=backend.build_tensor(np.array([1.0, -2.0]), dtype=qd.Float64),
                         backend=backend)
    node.setup()

    def loss(step, state):
        return backend.math.sum(node() ** 2)

    trainer = FunctionBasedTrainer(
        OptimizationPhase(Adam(backend=backend), 0.1, STEPS), [loss], [node],
        callbacks=[make_logger()], save_path=str(tmp_path / "run"), log_interval=INTERVAL,
    )
    trainer.run()

    expected = {entry.iteration: next(iter(entry.losses.values())) for entry in trainer.train_state.history}
    written = read(Path(trainer.train_state.save_path))
    assert written.keys() == expected.keys() and len(written) >= STEPS // INTERVAL
    for iteration, value in written.items():
        assert value == pytest.approx(_loss_value(expected[iteration]), rel=1e-6)


def _loss_value(losses) -> float:
    """The single training loss of a history entry."""
    return float(next(iter(losses.values()))) if isinstance(losses, dict) else float(losses)
