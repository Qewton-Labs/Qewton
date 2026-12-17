"""Renderer-neutral results returned by ``Plot.evaluate()``.

A Result is one state of one drawn primitive, including how it is drawn;
a renderer draws it with the artist for its class. A plot with a result
of its own kind keeps it in its package, e.g.
:class:`~qewton.visualization.plots.graph.result.GraphLayoutResult`.
"""

from dataclasses import dataclass

import numpy as np

from qewton.visualization.scales import ColorScale


@dataclass(kw_only=True)
class Result:
    """One state of one drawn primitive.

    Positions have one column per position channel (x, y, z); `values`
    are the values of the color channel, one per element.

    Args:
        label: Legend entry, or None for no entry.
        color_index: Index of the categorical color of every element (one
            per drawn copy of the figure) if no color channel is bound;
            the renderer's theme gives the color. None for the theme's
            line color, of marks that are no data (e.g. the edges of a
            graph).
        color_scale: Maps `values` to colors if a color channel is bound,
            else None.
        color_title: Title of the colorbar.
        opacity: Opacity of every element.

    Attributes:
        legend_entry (bool): Whether a legend tells it apart: it has a
            label and one color of the theme, not colors of its values
            (their colorbar tells those apart) or of its data (an image).
    """

    label: str | None = None
    color_index: int | None = 0
    color_scale: ColorScale | None = None
    color_title: str | None = None
    opacity: float = 1.0

    @property
    def legend_entry(self) -> bool:
        return self.label is not None and self.color_scale is None


@dataclass(kw_only=True)
class HeatmapResult(Result):
    """Values on a rectilinear 2D grid, drawn as colored cells.

    Args:
        x: Coordinates along x, shape ``(nx,)``.
        y: Coordinates along y, shape ``(ny,)``.
        values: Shape ``(ny, nx)``.
    """

    x: np.ndarray
    y: np.ndarray
    values: np.ndarray


@dataclass(kw_only=True)
class SurfaceResult(Result):
    """Filled triangles, flat in 2D or a surface in 3D.

    Args:
        positions: Shape ``(n_points, dim)``.
        cells: Triangles as point indices, shape ``(n_cells, 3)``.
        values: One value per point, or None for a uniform color.
        show_edges: Whether the cell edges are drawn.
    """

    positions: np.ndarray
    cells: np.ndarray
    values: np.ndarray | None = None
    show_edges: bool = False


@dataclass(kw_only=True)
class LineResult(Result):
    """A line through points, colored along its length if `values` is set.

    Args:
        positions: Shape ``(n_points, dim)``.
        segments: Point index pairs to join, shape ``(n_segments, 2)``.
        values: One value per point, or None for a uniform color.
        width: Line width, or None for the theme's.
        dash: Dash pattern, e.g. ``"dash"``, or None for a solid line.
    """

    positions: np.ndarray
    segments: np.ndarray
    values: np.ndarray | None = None
    width: float | None = None
    dash: str | None = None


@dataclass(kw_only=True)
class MarkerResult(Result):
    """A marker per point.

    Args:
        positions: Shape ``(n_points, dim)``.
        values: One value per point, or None for a uniform color.
        size: Marker size, or None for the theme's.
        symbol: Marker symbol, or None for the default.
    """

    positions: np.ndarray
    values: np.ndarray | None = None
    size: float | None = None
    symbol: str | None = None


@dataclass(kw_only=True)
class BarResult(Result):
    """A bar per point, from its start (0 by default) to its end.

    Args:
        positions: Shape ``(n_points, 2)``: x and y of the end of each bar:
            its place along x and its end along y, or for horizontal bars
            its end along x and its place along y.
        values: One value per bar, or None for a uniform color.
        start: Where each bar starts along its length, shape
            ``(n_points,)``; None for 0.
        horizontal: Whether the bars lie along x.
    """

    positions: np.ndarray
    values: np.ndarray | None = None
    start: np.ndarray | None = None
    horizontal: bool = False


@dataclass(kw_only=True)
class ImageResult(Result):
    """Colors on a rectilinear 2D grid with uniform spacing.

    Args:
        x: Coordinates along x, shape ``(nx,)``.
        y: Coordinates along y, shape ``(ny,)``.
        colors: RGB or RGBA components in [0, 1], shape ``(ny, nx, 3)`` or
            ``(ny, nx, 4)``.
    """

    x: np.ndarray
    y: np.ndarray
    colors: np.ndarray

    @property
    def legend_entry(self) -> bool:
        return False


@dataclass(kw_only=True)
class ArrowResult(Result):
    """An arrow per point.

    Args:
        positions: Tails of the arrows, shape ``(n_points, dim)``.
        vectors: The arrows in data units, shape ``(n_points, dim)``.
        values: One value per arrow, or None for a uniform color.
    """

    positions: np.ndarray
    vectors: np.ndarray
    values: np.ndarray | None = None


@dataclass(frozen=True)
class ParallelDimension:
    """One axis of a parallel coordinates plot.

    Args:
        title: Axis title.
        values: One value per drawn row, in drawn values (e.g. log10 of a
            log column, codes of a categorical one).
        range: Range of the axis, in drawn values.
        ticks: Tick positions and labels, or None for automatic ticks.
    """

    title: str
    values: np.ndarray
    range: tuple[float, float]
    ticks: tuple[list[float], list[str]] | None = None


@dataclass(kw_only=True)
class ParallelCoordinatesResult(Result):
    """A line per row through one vertical axis per column.

    Args:
        dimensions: The axes, in order.
        values: One value per row, or None for a uniform color.
    """

    dimensions: list[ParallelDimension]
    values: np.ndarray | None = None
