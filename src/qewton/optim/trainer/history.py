"""The loss history of a training as a plot: a line per objective and the
total over the iterations, on a logarithmic loss axis."""

import math

from qewton.optim.base import EvaluationPhase
from qewton.optim.trainer.training_controllers import LogEntry
from qewton.visualization.axes import PositionAxis
from qewton.visualization.layout import Overlay
from qewton.visualization.plots.table import TableLine
from qewton.visualization.scales import Scale

#: The label of the line of the summed losses.
TOTAL = "total"


def loss_history_plot(
    history: list[LogEntry], phase: EvaluationPhase = EvaluationPhase.TRAIN
) -> Overlay:
    """The losses a trainer recorded, e.g. ``trainer.train_state.history``.

    Draws a line per objective named in the history, and one of their sum
    (``"total"``) where every objective has a loss. Losses that are
    missing, not a number or not positive are left out, as the loss axis
    is logarithmic.

    Args:
        history: The recorded entries, in any order.
        phase: The evaluation phase whose losses are drawn.

    Returns:
        Overlay: The lines, for :class:`~qewton.visualization.Figure`;
            empty, titled "No losses recorded", if no loss can be drawn.

    Example:
        >>> Figure(loss_history_plot(trainer.train_state.history)).show()
    """
    names: list[str] = []
    for entry in history:
        for name in entry.losses.get(phase, {}):
            if name not in names:
                names.append(name)
    series: dict[str, tuple[list[float], list[float]]] = {}
    for entry in history:
        losses = entry.losses.get(phase, {})
        values = [losses.get(name) for name in names]
        for name, value in zip(names, values):
            _add(series, name, entry.iteration, value)
        if len(names) > 1 and all(_drawable(v) for v in values):
            _add(series, TOTAL, entry.iteration, sum(values))  # type: ignore[arg-type]
    lines = [
        TableLine(
            {"iteration": iterations, "loss": losses},
            x="iteration",
            y="loss",
            label=name,
        )
        for name in [*names, TOTAL]
        if name in series
        for iterations, losses in [series[name]]
    ]
    return Overlay(
        *lines,
        y=PositionAxis(scale=Scale(log=True), title="loss"),
        title=None if lines else "No losses recorded",
    )


def _drawable(value) -> bool:
    return value is not None and math.isfinite(value) and value > 0


def _add(series, name: str, iteration: int, value) -> None:
    if _drawable(value):
        its, losses = series.setdefault(name, ([], []))
        its.append(float(iteration))
        losses.append(float(value))
