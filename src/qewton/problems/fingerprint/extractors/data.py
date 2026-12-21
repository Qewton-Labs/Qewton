"""`DataFeatures`: how much data there is and where its values sit, read from the
shapes and the bound configurations of the array data, without reading values.

`DataLayout` reads the array data of one function; `sides` sorts the array data of
a task into the inputs, the varying given functions, and the outputs, the observed
unknowns.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from math import prod
from typing import TypeVar

import numpy as np

from qewton.config.axes import GeometryAxes
from qewton.geometries import DiscreteGeometry, Structure
from qewton.problems.equations import (
    ArrayData,
    BatchingAnalysis,
    FunctionSymbol,
    Layout,
    Task,
)
from qewton.problems.fingerprint.features import (
    Extractor,
    Feature,
    FeatureKind,
    FeatureName,
)

# The deviation of a step from the mean step along a grid axis, relative to it, up
# to which the grid counts as evenly spaced (coordinates may be float32).
EVEN_STEPS = 1e-4

Ordered = TypeVar("Ordered", bound=Enum)


def worst(found: Iterable[Ordered]) -> Ordered:
    """The last of enum members in the order of their declaration.

    Args:
        found: Members of one enum, at least one.

    Returns:
        The member declared last.
    """
    found = list(found)
    return max(found, key=list(type(found[0])).index)


class Discretization(Enum):
    """Where the values of a sample of a function sit, from the most structured:
    one value per sample, a grid, a mesh, or points without connections. A function
    in several coordinates has the least structured of theirs."""

    VALUES = "one value per sample"
    GRID = "grid"
    MESH = "mesh"
    POINTS = "points"


class GridSpacing(Enum):
    """How the points of a grid are spaced along its axes, from the best: evenly,
    not known (a grid without a geometry, at its array indices), or unevenly."""

    EVEN = "even"
    UNKNOWN = "unknown"
    UNEVEN = "uneven"


class Side(Enum):
    """The side of a task array data is on: the inputs, the data of the varying
    given functions, or the outputs, the observations of the unknowns."""

    INPUTS = "inputs"
    OUTPUTS = "outputs"


# The discretization of the points of a discrete geometry of each structure.
_OF_STRUCTURE = {
    Structure.GRID: Discretization.GRID,
    Structure.MESH: Discretization.MESH,
    Structure.POINTS: Discretization.POINTS,
}


@dataclass(frozen=True, eq=False)
class DataLayout:
    """The array data of a function, read from its shapes and bound configuration.

    Each `GeometryAxes` places the values along some coordinates: at the points of a
    discrete geometry, of its structure; without one, at a grid of array indices if
    it has an axis per component of its coordinates, else at points of unknown
    positions.

    Args:
        function: The function.
        data: Its array data.
        layout: The bound layout of the data.

    Attributes:
        function (FunctionSymbol): The function.
        data (ArrayData): The data.
        layout (Layout): The layout.
        geometry_axes (tuple of GeometryAxes): The axes of the positions, in the
            order of the coordinates of the function, however they are stored.
        field (bool): Whether a sample holds values at several points.
        discretization (Discretization): Where the values of a sample sit.
        fixed (bool): Whether every sample has the same points.
        positions_known (bool): Whether the positions of the points are known, from
            a discrete geometry or as the indices of a grid.
        spacing (GridSpacing or None): How the grids are spaced; None off a grid.
        points (tuple of int): The numbers of points of the samples, one per
            distinct shape, in increasing order.
    """

    function: FunctionSymbol
    data: ArrayData
    layout: Layout

    @cached_property
    def geometry_axes(self) -> tuple[GeometryAxes, ...]:
        stored = [
            a for a in self.layout.configuration.axes if isinstance(a, GeometryAxes)
        ]
        order = self.layout.coordinates

        def first(axes: GeometryAxes) -> int:
            # The place of the first coordinate the axes hold among the inputs.
            held = [q.quantity for q in axes.geometry.variable.quantities]
            return min((order.index(c) for c in held if c in order), default=len(order))

        return tuple(sorted(stored, key=first))

    @property
    def field(self) -> bool:
        return bool(self.geometry_axes)

    @cached_property
    def discretization(self) -> Discretization:
        if not self.field:
            return Discretization.VALUES
        return worst(_discretization(axes) for axes in self.geometry_axes)

    @property
    def fixed(self) -> bool:
        return all(d.size is not None for a in self.geometry_axes for d in a.shape)

    @property
    def positions_known(self) -> bool:
        return all(
            isinstance(axes.geometry, DiscreteGeometry)
            or _discretization(axes) is Discretization.GRID
            for axes in self.geometry_axes
        )

    @cached_property
    def spacing(self) -> GridSpacing | None:
        grids = [
            a for a in self.geometry_axes if _discretization(a) is Discretization.GRID
        ]
        return worst(_spacing(a) for a in grids) if grids else None

    @cached_property
    def points(self) -> tuple[int, ...]:
        configuration = self.layout.configuration
        places = [axes for axes in configuration.axes for _ in axes.shape]
        return tuple(
            sorted(
                {
                    prod(n for a, n in zip(places, shape) if isinstance(a, GeometryAxes))
                    for shape in self.layout.shapes
                }
            )
        )

    def where(self) -> str:
        """Where the values sit, as reasons give it.

        Returns:
            str: The discretization and, for a field, the points per sample.
        """
        text = self.discretization.value
        if self.field:
            text += f" of {'/'.join(map(str, self.points))} points"
        return text


def _discretization(axes: GeometryAxes) -> Discretization:
    # Where the axes place values: at a discrete geometry, of its structure; else a
    # grid with an axis per component, or points.
    geometry = axes.geometry
    if isinstance(geometry, DiscreteGeometry):
        return _OF_STRUCTURE[geometry.structure]
    if len(axes.shape) == geometry.variable.dim:
        return Discretization.GRID
    return Discretization.POINTS


def _spacing(axes: GeometryAxes) -> GridSpacing:
    # How grid axes are spaced: from the coordinates along the grid of a geometry,
    # unknown at array indices.
    geometry = axes.geometry
    if not isinstance(geometry, DiscreteGeometry):
        return GridSpacing.UNKNOWN
    for coordinates in geometry.axis_coordinates():
        steps = np.diff(np.asarray(coordinates, dtype=float))
        if len(steps) and np.ptp(steps) > EVEN_STEPS * abs(float(np.mean(steps))):
            return GridSpacing.UNEVEN
    return GridSpacing.EVEN


def layouts(task: Task) -> tuple[DataLayout, ...]:
    """The array data of a task, one per function and data.

    Args:
        task: The task.

    Returns:
        tuple of DataLayout: In the order of `task.layouts`.
    """
    return tuple(
        DataLayout(layout.function, data, layout) for data, layout in task.layouts.items()
    )


def sides(task: Task) -> dict[Side, tuple[DataLayout, ...]]:
    """The array data of the inputs and of the outputs of a task.

    Args:
        task: The task.

    Returns:
        dict: Each side with its array data: the inputs those of the given
        functions that vary, the outputs the observations of the unknowns.
    """
    varying = task.report[BatchingAnalysis].varying
    found = layouts(task)
    return {
        Side.INPUTS: tuple(
            d
            for d in found
            if task.given.get(d.function) is d.data and d.function in varying
        ),
        Side.OUTPUTS: tuple(d for d in found if task.observed.get(d.function) is d.data),
    }


class DataFeature(FeatureName):
    """The amount and layout of the array data (`DataFeatures`), read from its shapes
    only; absent for a task without array data. The `points.*` and `grids.*`
    features are about the fields among the inputs and outputs, and absent without
    one."""

    SAMPLES = (
        "data.samples",
        FeatureKind.INT,
        "The number of instances: the product of the numbers of instances of the "
        "batch axes; absent if one is open, as for a parameter domain.",
    )
    IN_MEMORY = (
        "data.in_memory",
        FeatureKind.BOOL,
        "Whether every array is held in memory; false if one is read on access, as "
        "from files.",
    )
    SHAPES_COMPLETE = (
        "data.shapes_complete",
        FeatureKind.BOOL,
        "Whether the shape of every sample is known; false if only some samples read "
        "on access were probed.",
    )
    INPUTS_DISCRETIZATIONS = (
        "data.inputs.discretizations",
        FeatureKind.CATEGORIES,
        "Where the values of the inputs sit: the varying given functions with array "
        "data.",
        Discretization,
    )
    INPUTS_FIELD = (
        "data.inputs.field",
        FeatureKind.BOOL,
        "Whether an input holds values at several points per sample.",
    )
    OUTPUTS_DISCRETIZATIONS = (
        "data.outputs.discretizations",
        FeatureKind.CATEGORIES,
        "Where the values of the outputs sit: the observations of the unknowns.",
        Discretization,
    )
    OUTPUTS_FIELD = (
        "data.outputs.field",
        FeatureKind.BOOL,
        "Whether an output holds values at several points per sample.",
    )
    POINTS_FIXED = (
        "data.points.fixed",
        FeatureKind.BOOL,
        "Whether every field has the same points in every sample.",
    )
    POINTS_PLACED = (
        "data.points.placed",
        FeatureKind.BOOL,
        "Whether the positions of the points of every field are known, from a "
        "geometry or as the indices of a grid.",
    )
    POINTS_MAX = (
        "data.points.max",
        FeatureKind.INT,
        "The most points in a sample of a field.",
    )
    GRIDS_SPACING = (
        "data.grids.spacing",
        FeatureKind.CATEGORY,
        "How the grids of the fields are spaced, the worst of them; absent without "
        "a field on a grid.",
        GridSpacing,
    )


class DataFeatures(Extractor):
    """The number of samples, the storage and the layout of the inputs and
    outputs."""

    produces = tuple(DataFeature)

    def extract(self, task: Task) -> Iterator[Feature]:
        every = layouts(task)
        if not every:
            return
        yield from self._samples(task)
        lazy = [d for d in every if not d.data.values.in_memory]
        yield DataFeature.IN_MEMORY.feature(not lazy, _named(lazy, "read on access"))
        partial = [d for d in every if not d.data.values.complete]
        yield DataFeature.SHAPES_COMPLETE.feature(not partial, _named(partial, "probed"))
        found = sides(task)
        for side, discretizations, field in (
            (Side.INPUTS, DataFeature.INPUTS_DISCRETIZATIONS, DataFeature.INPUTS_FIELD),
            (
                Side.OUTPUTS,
                DataFeature.OUTPUTS_DISCRETIZATIONS,
                DataFeature.OUTPUTS_FIELD,
            ),
        ):
            data = found[side]
            why = "; ".join(f"{d.function}: {d.where()}" for d in data)
            yield discretizations.feature({d.discretization for d in data}, why)
            yield field.feature(any(d.field for d in data))
        fields = [d for d in (*found[Side.INPUTS], *found[Side.OUTPUTS]) if d.field]
        if fields:
            yield from self._points(fields)

    @staticmethod
    def _samples(task: Task) -> Iterator[Feature]:
        # The number of instances, if every batch axes has a known number.
        counts = [task.instances.count(b) for b in task.instances.batch_axes]
        if None not in counts:
            why = " × ".join(map(str, counts)) + " instances" if counts else "no batch"
            yield DataFeature.SAMPLES.feature(prod(counts), why)

    @staticmethod
    def _points(fields: Sequence[DataLayout]) -> Iterator[Feature]:
        # Whether the points stay and are placed, how many, and the grid spacing.
        changing = [d for d in fields if not d.fixed]
        yield DataFeature.POINTS_FIXED.feature(
            not changing, _named(changing, "points differ between samples")
        )
        unplaced = [d for d in fields if not d.positions_known]
        yield DataFeature.POINTS_PLACED.feature(
            not unplaced, _named(unplaced, "positions unknown")
        )
        yield DataFeature.POINTS_MAX.feature(
            max(n for d in fields for n in d.points),
            "; ".join(f"{d.function}: {d.where()}" for d in fields),
        )
        spaced = {d.function: d.spacing for d in fields if d.spacing is not None}
        if spaced:
            yield DataFeature.GRIDS_SPACING.feature(
                worst(spaced.values()),
                "; ".join(f"{f}: {s.value}" for f, s in spaced.items()),
            )


def _named(data: Sequence[DataLayout], what: str) -> str:
    # The functions of some array data with what holds for them, e.g. "u: probed".
    return f"{', '.join(str(d.function) for d in data)}: {what}" if data else ""
