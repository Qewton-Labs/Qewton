"""TableBar: a bar per row of a table."""

import numpy as np

from qewton.visualization.axes import ControlAxis, Selector
from qewton.visualization.plots.result import BarResult, Result
from qewton.visualization.plots.table.base import TablePlot
from qewton.visualization.scales import ColorScale, Scale


class TableBar(TablePlot):
    """A bar per row: at its place along one axis, from a start to an end
    along the other; e.g. a time per category (``x="seconds",
    y="component", horizontal=True``) or intervals on lanes, a timeline
    (``start="start", x="end", y="lane", horizontal=True``).

    Args:
        table, color, color_scale, log_columns, controls, title, label: As
            for :class:`~qewton.visualization.plots.table.base.TablePlot`.
        x, y: Column names, or Selectors of column names: the place and the
            end of each bar (the end along x for horizontal bars).
        start: Column of the start of each bar along its length; None for
            0.
        horizontal: Whether the bars lie along x.

    Raises:
        ValueError: If the bars start at 0 on a log axis.

    Attributes:
        start (str or None): The start column.
        horizontal (bool): Whether the bars lie along x.
    """

    dim = 2

    def __init__(
        self,
        table,
        *,
        x: str | Selector,
        y: str | Selector,
        start: str | None = None,
        horizontal: bool = False,
        color: str | Selector | None = None,
        color_scale: ColorScale | list[ColorScale] | None = None,
        log_columns: tuple[str, ...] | list[str] = (),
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
        for reference in (*self._positions.values(), start):
            self._check_reference(reference)
        self.start = start
        self.horizontal = horizontal
        length = self._positions[self._length]
        lengths = length.candidates if isinstance(length, Selector) else [length]
        if start is None and set(lengths) & self.log_columns:
            raise ValueError("Bars on a log axis need a start column; they cannot start at 0.")

    @property
    def _length(self) -> str:
        # The channel along which the bars lie.
        return "x" if self.horizontal else "y"

    @property
    def positions(self) -> dict:
        return dict(self._positions)

    def train_scales(self, axes: dict[str, Scale]) -> None:
        """See :meth:`~qewton.visualization.plots.base.Plot.train_scales`;
        the axis along the bars also holds their starts."""
        super().train_scales(axes)
        for overlay_states in self._trained_copies():
            rows = self._rows(overlay_states)
            axes[self._length].train(self._starts(rows))

    def _starts(self, rows: np.ndarray) -> np.ndarray:
        # The starts of the drawn bars, in drawn values.
        if self.start is None:
            return np.zeros(int(rows.sum()))
        values = self.columns[self.start].values[rows]
        return np.log10(values) if self.current(self._positions[self._length]) in self.log_columns else values

    def build(self, rows: np.ndarray) -> Result:
        """See :meth:`~qewton.visualization.plots.table.base.TablePlot.build`."""
        columns = [self.drawn_values(self.current(reference), rows) for reference in self._positions.values()]
        return BarResult(
            positions=np.stack(columns, axis=1),
            values=self.color_values(rows),
            start=None if self.start is None else self._starts(rows),
            horizontal=self.horizontal,
        )
