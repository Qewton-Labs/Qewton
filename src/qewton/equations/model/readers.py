"""readers: read the stored sample shapes of a function into its `SampleLayout`.

A `SampleReader` reads each distinct sample shape (a `ShapeReading`) and settles on
the `SampleReading` of all of them (see `readings.py`). Which reader reads a
function's samples depends on whether its data has a DataConfiguration:

    ConfiguredReader   the configuration names every axis (see `axes.py`)
    InputOrderReader   the axes are read in the order of the inputs (see
                       `layout.py`), and placed at the points of the set the
                       samples lie on where their shapes match
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from math import prod
from typing import TYPE_CHECKING

from qewton.config.data_configurations.base import DataConfiguration
from qewton.config.variables import Variable
from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import SetNode, Shape
from qewton.equations.model.axes import (
    BatchRule,
    Discretization,
    SampleAxes,
    UnreadableShape,
)
from qewton.equations.model.layout import SampleLayout
from qewton.equations.model.points import PointLayout
from qewton.equations.model.readings import (
    ConfiguredReading,
    InputOrderReading,
    PlacedReading,
    SampleReading,
    ShapeReading,
)
from qewton.equations.model.samples import Samples
from qewton.geometries.base import DiscreteGeometry

if TYPE_CHECKING:
    from qewton.equations.model.task import Task


class SampleReader(ABC):
    """Reads the sample shapes of one function (see `layout.py`).

    `output` is the function's output shape, `on` the set its samples lie on (None
    if not known), `points` the point layout of that set if it has a discrete
    geometry, and `geometries` the discrete geometries of its coordinates. `stored`
    is the number of batch axes the data is stored with (see `BatchRule.stored`).
    """

    def __init__(
        self,
        function: FunctionSymbol,
        output: Shape,
        on: SetNode | None,
        task: Task | None,
        stored: int,
    ) -> None:
        self.function = function
        self.output = output
        self.on = on
        self.points = PointLayout.of(on, task) if on is not None else None
        self.geometries: dict[Variable, DiscreteGeometry] = (
            PointLayout.geometries(on, task) if on is not None else {}
        )
        self.stored = stored

    @staticmethod
    def of(
        function: FunctionSymbol,
        output: Shape,
        on: SetNode | None,
        task: Task | None = None,
        config: DataConfiguration | None = None,
        rule: BatchRule = BatchRule.ONE,
    ) -> SampleReader:
        """The reader of the samples of `function`, of output shape `output`, that
        lie on the set `on` (None if not known) of `task`, stored as `config`
        says (in the order of the inputs if None); `rule` says how many batch axes
        they have. Raises UnreadableShape if the configuration does not fit the
        function."""
        stored = rule.stored(config)
        if config is None:
            return InputOrderReader(function, output, on, task, stored)
        axes = SampleAxes.of(config, function, output, rule)
        return ConfiguredReader(function, output, on, task, stored, axes)

    def batch_shape(self, samples: Samples) -> Shape:
        """The number of instances along each batch axis of `samples`, in stored
        order. Raises UnreadableShape if the entries differ in them."""
        try:
            return samples.batch_shape(self.stored)
        except ValueError as problem:
            raise UnreadableShape(
                f"The data of {self.function.name}: {problem}"
            ) from problem

    def readings(self, samples: Samples) -> dict[Shape, ShapeReading]:
        """How each distinct sample shape of `samples` reads. Raises UnreadableShape
        if one reads as nothing, or if the numbers of instances do not fit (see
        `batch_shape`)."""
        self.batch_shape(samples)
        return {shape: self.read(shape) for shape in samples.shapes}

    def layout(self, samples: Samples) -> SampleLayout:
        """The layout of `samples`. Raises UnreadableShape if a shape reads as
        nothing, the shapes read as several discretizations, or the numbers of
        instances do not fit."""
        found = self.readings(samples)
        return SampleLayout(
            self.function,
            samples,
            self.reading(found, self._kind(found)),
            frozenset(r.size for r in found.values()),
            prod(self.output),
            self.batch_shape(samples),
        )

    @abstractmethod
    def read(self, shape: Shape) -> ShapeReading:
        """How one sample shape reads; raises UnreadableShape if it reads as
        nothing."""

    @abstractmethod
    def reading(
        self, readings: Mapping[Shape, ShapeReading], kind: Discretization
    ) -> SampleReading:
        """The reading of all samples, whose shapes read as `readings`, all laid out
        as `kind`."""

    def _kind(self, readings: Mapping[Shape, ShapeReading]) -> Discretization:
        """The one discretization all sample shapes read as; raises UnreadableShape
        if they read as several."""
        kinds = {r.discretization for r in readings.values()}
        if len(kinds) > 1:
            shapes = ", ".join(str(s) for s in sorted(readings))
            names = " and ".join(sorted(k.value for k in kinds))
            raise UnreadableShape(
                f"The samples of {self.function.name} have shapes {shapes}, which "
                f"read as {names}."
            )
        (kind,) = kinds
        return kind

    def _geometry_shapes(
        self, coordinates: Iterable[Variable]
    ) -> tuple[tuple[Variable, Shape], ...]:
        """Each of `coordinates` along which the set the samples lie on has a
        discrete geometry, with the shape of its points."""
        return tuple(
            (c, tuple(int(n) for n in self.geometries[c].shape))
            for c in coordinates
            if c in self.geometries
        )


class ConfiguredReader(SampleReader):
    """Reads samples whose DataConfiguration names every axis, as `axes`."""

    def __init__(
        self,
        function: FunctionSymbol,
        output: Shape,
        on: SetNode | None,
        task: Task | None,
        stored: int,
        axes: SampleAxes,
    ) -> None:
        super().__init__(function, output, on, task, stored)
        self.axes = axes

    def batch_shape(self, samples: Samples) -> Shape:
        """The number of instances along each batch axis; raises UnreadableShape
        also if the configuration gives other numbers."""
        shape = super().batch_shape(samples)
        self.axes.check_count(len(samples))
        return shape

    def read(self, shape: Shape) -> ShapeReading:
        body = self.axes.read(shape)
        return ShapeReading(self.axes.discretization, body)

    def reading(
        self, readings: Mapping[Shape, ShapeReading], kind: Discretization
    ) -> SampleReading:
        """The axes of the configuration, with each coordinate it gives no discrete
        geometry placed at the points of the geometry of the set the samples lie on,
        if every sample has their shape along it."""
        axes = self.axes.placed_on(self.geometries, [r.size for r in readings.values()])
        unplaced = self._geometry_shapes(
            c.coordinate for c in axes.coordinates if c.geometry is None
        )
        return ConfiguredReading(axes, self.on, unplaced=unplaced)


class InputOrderReader(SampleReader):
    """Reads samples in the order of the function's inputs, the components last."""

    def read(self, shape: Shape) -> ShapeReading:
        """A single number fits any output shape: it is a constant in every
        component."""
        if shape == ():
            return ShapeReading(Discretization.VALUES, ())
        bodies = self._bodies(shape)
        for body in bodies:
            if not body:
                return ShapeReading(Discretization.VALUES, ())
            if self.points is not None and body == self.points.shape:
                kind = Discretization.of(self.points.structure)
                return ShapeReading(kind, body, placed=True)
        dims = [c.dim for c in self.function.coordinates()]
        for body in bodies:
            splits = _splits(body, dims)
            if splits:
                # Several ways to read one shape: say points, which promises the least.
                grid = len(splits) == 1 and Discretization.POINTS not in splits[0]
                kind = Discretization.GRID if grid else Discretization.POINTS
                return ShapeReading(kind, body)
        raise UnreadableShape(self._expected(shape))

    def reading(
        self, readings: Mapping[Shape, ShapeReading], kind: Discretization
    ) -> SampleReading:
        """Placed at the points of the set the samples lie on if every sample sits
        at them, else read without knowing where the values sit."""
        coordinates = self.function.coordinates()
        if self.points is not None and all(r.placed for r in readings.values()):
            geometries = [self.geometries.get(c) for c in coordinates]
            return PlacedReading(
                self.function,
                kind,
                self.on,  # type: ignore[arg-type]
                self.points.structure,
                () if None in geometries else tuple(geometries),  # type: ignore[arg-type]
            )
        unplaced = self._geometry_shapes(coordinates) if self.points is not None else ()
        return InputOrderReading(self.function, kind, unplaced=unplaced)

    def _bodies(self, shape: Shape) -> list[Shape]:
        """The point layouts a sample of this shape may have, most likely first: its
        shape without the output's, and for a scalar also without a trailing 1."""
        output = self.output
        found = []
        if not output and shape and shape[-1] == 1:
            found.append(shape[:-1])
        if not output:
            found.append(shape)
        elif shape[-len(output) :] == output:
            found.append(shape[: -len(output)])
        return found

    def _expected(self, shape: Shape) -> str:
        """The error for a sample shape that reads as nothing, with what would read."""
        name = self.function.name
        value = f"{self.output}" if self.output else "()"
        coordinates = self.function.coordinates()
        if not coordinates:
            return (
                f"A sample of {name} has shape {shape}, but {name} has no inputs, so a "
                f"sample is one value of shape {value}."
            )
        blocks = []
        for coordinate in coordinates:
            axis, dim = str(coordinate.name), coordinate.dim
            if dim > 1:
                grid = ", ".join(f"n_{axis}{i + 1}" for i in range(dim))
                blocks.append(f"{axis}: ({grid}) or (n_{axis})")
            else:
                blocks.append(f"{axis}: (n_{axis})")
        return (
            f"A sample of {name} has shape {shape}; expected shape {value} for one "
            f"value, or one block of axes per input ({'; '.join(blocks)}) followed by "
            f"the output shape {value}."
        )


def _splits(body: Shape, dims: list[int]) -> list[tuple[Discretization, ...]]:
    """Each way to read `body` as one block per coordinate: `dim` axes for a grid
    over it, one axis for a list of its points."""
    if not dims:
        return [()] if not body else []
    found = []
    dim, rest = dims[0], dims[1:]
    if len(body) >= dim:
        found += [(Discretization.GRID, *t) for t in _splits(body[dim:], rest)]
    if dim > 1 and body:
        found += [(Discretization.POINTS, *t) for t in _splits(body[1:], rest)]
    return found
