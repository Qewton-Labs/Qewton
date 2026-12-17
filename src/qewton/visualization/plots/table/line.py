"""TableLine: a line through the rows of a table."""

import numpy as np

from qewton.visualization.axes import ControlAxis, Selector
from qewton.visualization.plots.result import LineResult, Result
from qewton.visualization.plots.table.base import TablePlot
from qewton.visualization.scales import ColorScale


class TableLine(TablePlot):
    """A line through the rows in the order of x, e.g. a loss over the
    iterations of a training; colored along its length by a third column.

    Args:
        table, color, color_scale, log_columns, controls, title, label: As
            for :class:`~qewton.visualization.plots.table.base.TablePlot`.
        x, y: Column names, or Selectors of column names.
        width: Line width, or None for the theme's.
        dash: Dash pattern, e.g. ``"dash"``, or None for a solid line.

    Attributes:
        width (float or None): Line width.
        dash (str or None): Dash pattern.
    """

    dim = 2

    def __init__(
        self,
        table,
        *,
        x: str | Selector,
        y: str | Selector,
        color: str | Selector | None = None,
        color_scale: ColorScale | list[ColorScale] | None = None,
        log_columns: tuple[str, ...] | list[str] = (),
        width: float | None = None,
        dash: str | None = None,
        controls: tuple[ControlAxis, ...] | list[ControlAxis] = (),
        title: str | None = None,
        label: str | None = None,
    ) -> None:
        super().__init__(
            table,
            color=color,
            color_scale=color_scale,
            log_columns=log_columns,
            controls=controls,
            title=title,
            label=label,
        )
        self._positions = {"x": x, "y": y}
        for reference in self._positions.values():
            self._check_reference(reference)
        self.width = width
        self.dash = dash

    @property
    def positions(self) -> dict:
        return dict(self._positions)

    def build(self, rows: np.ndarray) -> Result:
        """See :meth:`~qewton.visualization.plots.table.base.TablePlot.build`."""
        columns = [
            self.drawn_values(self.current(reference), rows)
            for reference in self._positions.values()
        ]
        positions = np.stack(columns, axis=1)
        order = np.argsort(positions[:, 0], kind="stable")
        return LineResult(
            positions=positions,
            segments=np.stack([order[:-1], order[1:]], axis=1),
            values=self.color_values(rows),
            width=self.width,
            dash=self.dash,
        )
