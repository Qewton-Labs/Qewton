"""axes: which array axis of a sample holds what, as a `DataConfiguration` says.

Without a configuration, a sample is read in the order of its function's inputs (see
`layout.py`). A configuration names every axis of the data as it is given:

    times = GridGeometry(t, np.linspace(0, 1, 10)[:, None])
    config = DataConfiguration(
        BatchAxes(None),           # the instances, first, for data per instance
        GeometryAxes(times),       # t at 10 times, whose values are kept
        GeometryAxes(mesh),        # x at the nodes of a mesh
        FeatureAxes(shape=(3,)),   # the 3 output components
    )
    eq.learn(inputs=[a], outputs={u: eq.FunctionData(u_samples, config=config)})

A `GeometryAxes` holds a geometry of one coordinate of the function, or of a product
of several (a `ProductDiscreteGeometry`, a grid over x * t), and every coordinate has
exactly one. A discrete geometry places the values at its points, so their positions
are known, and with them the values of the coordinate, such as the times of a time
grid (`CoordinateAxes.values`). A continuous geometry only names its coordinate; its
axes then give the layout: as many as the coordinate has dimensions for a grid, one
for a list of points (`GeometryAxes(interval, shape=(10,))`). The `FeatureAxes`, if
any, hold the output components and may stand anywhere; without them a sample is
scalar.

The `BatchAxes` come first, one per batch axis of the task the data varies along
(see `batches.py`): one for a varying function, one per varying function it depends
on for observations of an unknown, none for a single value (`BatchRule`). The same
`BatchAxes` object in the configurations of several functions is the same batch axis.

`SampleAxes.order` moves the axes of a stored sample into the order the analysis
reads: the coordinates in the order of the function's inputs, the components last.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from math import prod
from typing import Any

import numpy as np

from qewton.config.axes import (
    Axes,
    BatchAxes,
    FeatureAxes,
    GeometryAxes,
)
from qewton.config.data_configurations.base import DataConfiguration
from qewton.config.variables import Variable
from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import Shape, coordinates_text, coordinate_factors
from qewton.geometries.base import DiscreteGeometry, Geometry, Structure

Lengths = tuple[int | None, ...]


class Discretization(Enum):
    """How one sample of a function is laid out: one value, values on a grid (an
    array axis per coordinate component), or values at a list of points."""

    VALUES = "one value per sample"
    GRID = "grid"
    POINTS = "points"

    @classmethod
    def of(cls, structure: Structure) -> Discretization:
        """How values at the points of a geometry connected as `structure` are laid
        out: on a grid for a grid, else at a list of points."""
        return cls.GRID if structure is Structure.GRID else cls.POINTS

    def points_named(self, structure: Structure | None) -> str:
        """What the points of values laid out so are called, at the points of a
        geometry connected as `structure` (None without one): "grid points",
        "mesh nodes" or "points"."""
        if self is Discretization.GRID:
            return POINT_NAMES[Structure.GRID]
        return POINT_NAMES.get(structure, POINT_NAMES[Structure.POINTS])  # type: ignore[arg-type]


# What the points of a geometry of each structure are called.
POINT_NAMES = {
    Structure.GRID: "grid points",
    Structure.MESH: "mesh nodes",
    Structure.POINTS: "points",
}


class GridSpacing(Enum):
    """How the points of a grid are spaced along its axes: evenly, unevenly, or not
    known (a grid read without a geometry, whose points are its array indices)."""

    EVEN = "even"
    UNEVEN = "uneven"
    UNKNOWN = "unknown"

    @classmethod
    def worst(cls, found: Iterable[GridSpacing]) -> GridSpacing | None:
        """Uneven if one is, else unknown if one is, else even; None for none."""
        found = set(found)
        for spacing in (cls.UNEVEN, cls.UNKNOWN, cls.EVEN):
            if spacing in found:
                return spacing
        return None


# The deviation of a step from the mean step of a grid axis, relative to it, up to
# which the grid counts as evenly spaced (coordinates may be float32).
EVEN_STEPS = 1e-4


class BatchRule(Enum):
    """How many BatchAxes the data of a function starts with: none (a single value,
    of a fixed function or of observations when nothing varies), one (a varying
    function, along its own batch axis), or any number (observations of an unknown,
    one per batch axis it depends on)."""

    NONE = "none"
    ONE = "one"
    ANY = "any"

    def stored(self, config: DataConfiguration | None) -> int:
        """The number of batch axes data under this rule is stored with: one per
        BatchAxes its configuration `config` starts with; without one, a single
        axis of instances unless it takes a single value."""
        if config is not None:
            return len(SampleAxes.batch_axes_of(config))
        return 0 if self is BatchRule.NONE else 1


class UnreadableShape(ValueError):
    """Data whose axes do not read: a sample shape that reads as one value, a grid
    or points in no way, or a DataConfiguration that does not fit its function or
    its samples."""


@dataclass(frozen=True)
class CoordinateAxes:
    """The array axes of a sample along one coordinate of its function.

    `shape` holds the lengths of the axes, None where the configuration leaves them
    open, and `discretization` whether they hold a grid over the coordinate or a list
    of its points. `geometry` is the discrete geometry whose points the values sit
    at, None if their positions are not known.
    """

    coordinate: Variable
    shape: Lengths
    discretization: Discretization
    geometry: DiscreteGeometry | None = None

    @property
    def structure(self) -> Structure | None:
        """How the points of the geometry are connected; None without one."""
        return None if self.geometry is None else self.geometry.structure

    @property
    def positions_known(self) -> bool:
        """Whether the positions of the points are known: from a geometry, or as a
        grid, whose points are its array indices."""
        return self.geometry is not None or self.discretization is Discretization.GRID

    @property
    def spacing(self) -> GridSpacing | None:
        """How the points are spaced along the grid axes; None if the values are no
        grid."""
        if self.discretization is not Discretization.GRID:
            return None
        if self.geometry is None or self.geometry.structure is not Structure.GRID:
            return GridSpacing.UNKNOWN
        for coordinates in self.geometry.axis_coordinates():
            steps = np.diff(np.asarray(coordinates, dtype=float))
            if len(steps) == 0:
                continue
            mean = float(np.mean(steps))
            if np.max(np.abs(steps - mean)) > EVEN_STEPS * abs(mean):
                return GridSpacing.UNEVEN
        return GridSpacing.EVEN

    def values(self) -> np.ndarray | None:
        """The values of a one-dimensional coordinate along its axis, e.g. the
        times of a time grid; None if no geometry gives them."""
        if self.geometry is None or self.coordinate.dim != 1:
            return None
        return self.geometry.coordinates()[:, 0]

    def placed_at(self, geometry: DiscreteGeometry) -> CoordinateAxes:
        """These axes with their values at the points of `geometry`."""
        kind = Discretization.of(geometry.structure)
        return replace(self, discretization=kind, geometry=geometry)

    def positions(self) -> np.ndarray | None:
        """The points along this coordinate, one row each in the order of the
        values: the coordinates of the points of the geometry, or for a grid
        without a geometry its array indices; None if not known. The lengths of
        the axes must be known. Raises UnreadableShape if the geometry has another
        number of points than the axes."""
        if None in self.shape:
            raise UnreadableShape(
                f"The axes of {self.coordinate.name} have open lengths {self.shape}; "
                "their positions are known once a sample gives the lengths."
            )
        if self.geometry is not None:
            points = np.asarray(self.geometry.coordinates(), dtype=float)
        elif self.discretization is Discretization.GRID:
            grids = np.meshgrid(
                *(np.arange(n, dtype=float) for n in self.shape), indexing="ij"  # type: ignore[arg-type]
            )
            points = np.stack([grid.ravel() for grid in grids], axis=1)
        else:
            return None
        count = prod(self.shape)  # type: ignore[arg-type]
        if len(points) != count:
            raise UnreadableShape(
                f"The geometry of {self.coordinate.name} has {len(points)} points, "
                f"but its axes hold {count} values."
            )
        return points

    def describe(self, size: Shape) -> str:
        """Where the values along this coordinate sit, for axes of lengths `size`."""
        name = self.coordinate.name
        if self.discretization is Discretization.GRID and len(size) > 1:
            return f"a {' × '.join(map(str, size))} grid of {name}"
        what = self.discretization.points_named(self.structure)
        return f"{prod(size)} {what} of {name}"


@dataclass(frozen=True)
class SampleAxes:
    """Which axis of a sample of `function` holds what, as `config` gives it.

    `batch` holds the lengths of the BatchAxes (None where open); the data is stored
    along the first, and each stored entry starts with the others. `coordinates`
    holds the axes of each coordinate of the function, in the order of its inputs,
    and `components` the lengths of the output components (those of the FeatureAxes;
    () without them). `labels` and `lengths` name the axes of a stored entry in their
    order and give their lengths. `order` moves the axes of one instance, an entry
    without its batch axes, into reading order, the coordinates in order and the
    components last; None if they are stored so.
    """

    function: FunctionSymbol
    config: DataConfiguration
    batch: Lengths
    coordinates: tuple[CoordinateAxes, ...]
    components: Lengths
    labels: tuple[str, ...]
    lengths: Lengths
    order: tuple[int, ...] | None

    @classmethod
    def of(
        cls,
        config: DataConfiguration,
        function: FunctionSymbol,
        output: Shape,
        rule: BatchRule,
    ) -> SampleAxes:
        """The axes `config` gives the samples of `function`, whose output has shape
        `output`; `rule` says how many BatchAxes it may start with. Raises
        UnreadableShape if the configuration does not fit."""
        return ConfigurationReader(function, output, rule).read(config)

    @staticmethod
    def batch_axes_of(config: DataConfiguration | None) -> tuple[Axes, ...]:
        """The BatchAxes `config` starts with, each as the axes that stands for it
        and all merged into it; () without a configuration."""
        found = []
        for axes in config.axes if config is not None else ():
            if not isinstance(axes, BatchAxes):
                break
            found.append(axes.representative)
        return tuple(found)

    def __getitem__(self, coordinate: Variable) -> CoordinateAxes:
        for axes in self.coordinates:
            if axes.coordinate == coordinate:
                return axes
        raise KeyError(coordinate)

    @property
    def discretization(self) -> Discretization:
        """One value without coordinates, a grid if every coordinate is on one, else
        points."""
        if not self.coordinates:
            return Discretization.VALUES
        if all(c.discretization is Discretization.GRID for c in self.coordinates):
            return Discretization.GRID
        return Discretization.POINTS

    @property
    def structure(self) -> Structure | None:
        """How the points of all coordinates are connected, as for a product of
        their geometries; None if a coordinate has no geometry."""
        structures = {c.structure for c in self.coordinates}
        if not self.coordinates or None in structures:
            return None
        return Structure.of_product(structures)  # type: ignore[arg-type]

    @property
    def placed(self) -> frozenset[Variable]:
        """The coordinates whose points sit at those of a geometry."""
        return frozenset(c.coordinate for c in self.coordinates if c.geometry)

    @property
    def positions_known(self) -> bool:
        """Whether the positions of the points are known along every coordinate."""
        return all(c.positions_known for c in self.coordinates)

    def placed_on(
        self, geometries: Mapping[Variable, DiscreteGeometry], bodies: Iterable[Shape]
    ) -> SampleAxes:
        """These axes, with each coordinate that has no geometry placed at the points
        of its geometry in `geometries`, if every point layout in `bodies` has their
        shape along it."""
        parts = [self.split(body) for body in bodies]
        coordinates = []
        for i, axes in enumerate(self.coordinates):
            geometry = geometries.get(axes.coordinate)
            if axes.geometry is None and geometry is not None and parts:
                shape = tuple(int(n) for n in geometry.shape)
                if all(part[i] == shape for part in parts):
                    axes = axes.placed_at(geometry)
            coordinates.append(axes)
        return replace(self, coordinates=tuple(coordinates))

    def check_count(self, count: int) -> None:
        """Raise UnreadableShape if `count` stored entries differ from the length of
        the first BatchAxes."""
        if self.batch and self.batch[0] is not None and count != self.batch[0]:
            raise UnreadableShape(
                f"{self.function.name} has {count} samples, but the BatchAxes of its "
                f"DataConfiguration have {self.batch[0]}."
            )

    def batch_lengths(self, shape: Shape) -> Shape:
        """The lengths of the BatchAxes after the first in a stored entry of shape
        `shape`."""
        return tuple(shape[: max(len(self.batch) - 1, 0)])

    def read(self, shape: Shape) -> Shape:
        """The point layout of a stored entry of shape `shape`: its lengths along
        the coordinates, in the order of the inputs. Raises UnreadableShape if the
        shape does not fit."""
        if not _fits(shape, self.lengths):
            expected = ", ".join(
                f"{label}: {'any' if n is None else n}"
                for label, n in zip(self.labels, self.lengths)
            )
            raise UnreadableShape(
                f"A sample of {self.function.name} has shape {shape}, but its "
                f"DataConfiguration gives ({expected})."
            )
        arranged = self._arranged(shape[len(self.batch_lengths(shape)) :])
        return arranged[: sum(len(c.shape) for c in self.coordinates)]

    def split(self, body: Shape) -> list[Shape]:
        """The lengths of a point layout along each coordinate."""
        found, start = [], 0
        for axes in self.coordinates:
            found.append(tuple(body[start : start + len(axes.shape)]))
            start += len(axes.shape)
        return found

    def describe(self, body: Shape) -> str:
        """Where the values of a sample with point layout `body` sit."""
        parts = self.split(body)
        return " × ".join(c.describe(size) for c, size in zip(self.coordinates, parts))

    def arrange(self, tensor: Any, math: Any) -> Any:
        """`tensor`, one instance, with its axes in reading order; `math` is the
        math of its backend."""
        return tensor if self.order is None else math.transpose(tensor, self.order)

    def _arranged(self, shape: Shape) -> Shape:
        return shape if self.order is None else tuple(shape[i] for i in self.order)


class ConfigurationReader:
    """Reads a DataConfiguration against the function its data belongs to: the
    function, the shape of its output and the `BatchRule` of its data. Each kind of
    axes after the BatchAxes is read by its entry in `readers`.

    While reading, `found` collects the axes of each coordinate with their stored
    positions, `components` and `feature` the lengths and positions of the output
    components, and `labels` and `lengths` name and measure every stored axis.
    """

    def __init__(self, function: FunctionSymbol, output: Shape, rule: BatchRule) -> None:
        self.function = function
        self.output = output
        self.rule = rule
        self.inputs = function.coordinates()
        self.found: dict[Variable, tuple[CoordinateAxes, list[int]]] = {}
        self.components: Lengths = ()
        self.feature: list[int] = []
        self.labels: list[str] = []
        self.lengths: list[int | None] = []
        self.start = 0
        self.readers: dict[type[Axes], Callable[[Any], None]] = {
            GeometryAxes: self._read_geometry,
            FeatureAxes: self._read_feature,
        }

    def read(self, config: DataConfiguration) -> SampleAxes:
        """The axes `config` gives; raises UnreadableShape if it does not fit."""
        axes = list(config.axes)
        self._check_open(config, axes)
        batch = self._batch(axes)
        self.labels = [BatchAxes.kind_label] * max(len(batch) - 1, 0)
        self.lengths = list(batch[1:])
        self.start = len(self.lengths)
        for entry in axes:
            reader = self.readers.get(type(entry))
            if reader is None:
                self._fail(
                    "each axes of its DataConfiguration are a GeometryAxes or a "
                    f"FeatureAxes, after the BatchAxes; got {entry}"
                )
            reader(entry)  # type: ignore[misc]
        self._check_components(self.components)
        missing = [c for c in self.inputs if c not in self.found]
        if missing:
            self._fail(
                "its DataConfiguration has no GeometryAxes for "
                f"{coordinates_text(missing)}; give one per input"
            )
        return self._axes(config, batch)

    def _read_geometry(self, entry: GeometryAxes) -> None:
        """Record the axes of each coordinate a GeometryAxes holds."""
        for coordinate_axes in self._coordinates(entry):
            self._add(coordinate_axes, len(self.lengths) - self.start)
            self.labels += [str(coordinate_axes.coordinate.name)] * len(
                coordinate_axes.shape
            )
            self.lengths += coordinate_axes.shape

    def _read_feature(self, entry: FeatureAxes) -> None:
        """Record the axes of the output components."""
        self.components = _lengths(entry)
        first = len(self.lengths) - self.start
        self.feature = list(range(first, first + len(self.components)))
        self.labels += [entry.kind_label] * len(self.components)
        self.lengths += self.components

    def _axes(self, config: DataConfiguration, batch: Lengths) -> SampleAxes:
        """The axes read, with the order that moves them into reading order."""
        order = tuple([i for c in self.inputs for i in self.found[c][1]] + self.feature)
        return SampleAxes(
            self.function,
            config,
            batch,
            tuple(self.found[c][0] for c in self.inputs),
            self.components,
            tuple(self.labels),
            tuple(self.lengths),
            None if order == tuple(range(len(order))) else order,
        )

    def _check_open(self, config: DataConfiguration, axes: list[Axes]) -> None:
        """Fail if an axis is left open by an ellipsis."""
        if any(
            entry.is_ellipsis or any(dim.is_ellipsis for dim in entry.shape)
            for entry in axes
        ):
            self._fail(
                f"its DataConfiguration {config} leaves axes open with an ellipsis; "
                "name each axis, e.g. GeometryAxes(geometry, shape=(n,))"
            )

    def _batch(self, axes: list[Axes]) -> Lengths:
        """Take the BatchAxes off the front of `axes` and return their lengths; fail
        if there are not as many as the rule allows, or some come later."""
        batch: list[int | None] = []
        while axes and isinstance(axes[0], BatchAxes):
            entry = axes.pop(0)
            if len(entry.shape) != 1:
                self._fail(
                    "each BatchAxes of its DataConfiguration has one axis, the "
                    "instances, e.g. BatchAxes(None)"
                )
            batch += _lengths(entry)
        if any(isinstance(entry, BatchAxes) for entry in axes):
            self._fail("the BatchAxes of its DataConfiguration come first")
        rule = self.rule
        if rule is BatchRule.ONE and len(batch) != 1:
            self._fail(
                "it varies along one batch axis, its own, so its DataConfiguration "
                f"starts with one BatchAxes, e.g. BatchAxes(None), not {len(batch)}"
            )
        if rule is BatchRule.NONE and batch:
            self._fail(
                "it takes a single value, so its DataConfiguration has no BatchAxes"
            )
        return tuple(batch)

    def _coordinates(self, axes: GeometryAxes) -> list[CoordinateAxes]:
        """The axes of each coordinate a GeometryAxes holds."""
        geometry = axes.geometry
        lengths = _lengths(axes)
        covered = self._covered(geometry)
        if isinstance(geometry, DiscreteGeometry):
            shape = tuple(int(n) for n in geometry.shape)
            if not _fits(shape, lengths):
                self._fail(
                    f"the GeometryAxes of {geometry.variable.name} have lengths "
                    f"{lengths}, but its geometry has points of shape {shape}"
                )
            return self._split(geometry, covered)
        if len(covered) > 1:
            self._fail(
                f"the geometry of {geometry.variable.name} has no points, so its axes "
                f"cannot be split into {coordinates_text(covered)}; give each its own "
                "GeometryAxes, or a discrete geometry of the product"
            )
        (coordinate,) = covered
        if len(lengths) == coordinate.dim:
            return [CoordinateAxes(coordinate, lengths, Discretization.GRID)]
        if len(lengths) == 1:
            return [CoordinateAxes(coordinate, lengths, Discretization.POINTS)]
        return self._fail(
            f"{coordinate.name} has {coordinate.dim} dimensions, so its GeometryAxes "
            f"have {coordinate.dim} axes for a grid or one for a list of points, not "
            f"{len(lengths)}"
        )

    def _covered(self, geometry: Geometry) -> tuple[Variable, ...]:
        """The coordinates of the function a geometry is over; fail for one over
        none, a part of a coordinate, or a coordinate the function has not."""
        variable = geometry.variable
        if variable.is_empty:
            self._fail(
                "a GeometryAxes of its DataConfiguration has a geometry without a "
                "coordinate; give it a geometry of "
                f"{coordinates_text(self.inputs) or 'none'}"
            )
        covered = coordinate_factors(variable)
        if variable.dim != sum(c.dim for c in covered):
            self._fail(
                f"the geometry of {variable.name} is over a part of "
                f"{coordinates_text(covered)}; give one over all of it"
            )
        extra = [c for c in covered if c not in self.inputs]
        if extra:
            self._fail(
                f"it does not depend on {coordinates_text(extra)}, which a "
                "GeometryAxes of its DataConfiguration holds"
            )
        return covered

    def _split(
        self, geometry: DiscreteGeometry, covered: tuple[Variable, ...]
    ) -> list[CoordinateAxes]:
        """The axes of each coordinate of a discrete geometry: the geometry itself
        for one coordinate, its factors, one run of them per coordinate, for a
        product."""
        shape = tuple(int(n) for n in geometry.shape)
        if len(covered) == 1:
            kind = Discretization.of(geometry.structure)
            return [CoordinateAxes(covered[0], shape, kind, geometry)]
        found = []
        for run in self._runs(geometry, covered):
            part = run[0] if len(run) == 1 else geometry.subproduct(run)
            if not isinstance(part, DiscreteGeometry):
                return self._fail(
                    f"a factor of the geometry of {geometry.variable.name} has no points"
                )
            found += self._split(part, self._covered(part))
        return found

    def _runs(
        self, geometry: DiscreteGeometry, covered: tuple[Variable, ...]
    ) -> list[list[Geometry]]:
        """The factors of a product geometry, one run per coordinate: factors over
        parts of one coordinate (the axes of a grid of x) form one run."""
        if not geometry.factors:
            return self._fail(
                f"the geometry of {geometry.variable.name} is no product, so its axes "
                f"cannot be split into {coordinates_text(covered)}"
            )
        runs: list[tuple[Variable | None, list[Geometry]]] = []
        for factor in geometry.factors:
            if factor.variable.is_empty:
                return self._fail(
                    f"a factor of the geometry of {geometry.variable.name} has no "
                    "coordinate"
                )
            of = coordinate_factors(factor.variable)
            whole = of[0] if len(of) == 1 and factor.variable.dim < of[0].dim else None
            if whole is not None and runs and runs[-1][0] == whole:
                runs[-1][1].append(factor)
            else:
                runs.append((whole, [factor]))
        return [run for _, run in runs]

    def _add(self, axes: CoordinateAxes, start: int) -> None:
        """Record the axes of a coordinate, stored from position `start`."""
        if axes.coordinate in self.found:
            self._fail(
                f"{axes.coordinate.name} has more than one GeometryAxes in its "
                "DataConfiguration"
            )
        self.found[axes.coordinate] = (
            axes,
            list(range(start, start + len(axes.shape))),
        )

    def _check_components(self, components: Lengths) -> None:
        """Fail if the FeatureAxes do not hold the output components: the output
        shape, flattened or not, and for a scalar none or one axis of 1."""
        output = self.output
        flat = (prod(output),) if output else (1,)
        if _fits(output, components) or _fits(flat, components):
            return
        value = f"output shape {output}" if output else "a scalar output"
        self._fail(
            f"it has {value}, but the FeatureAxes of its DataConfiguration have "
            f"lengths {components}"
        )

    def _fail(self, reason: str) -> Any:
        raise UnreadableShape(
            f"The data of {self.function.name} does not read: {reason}."
        )


def _lengths(axes: Axes) -> Lengths:
    """The lengths of the dims of `axes`, None where open."""
    return tuple(None if dim.size is None else int(dim.size) for dim in axes.shape)


def _fits(shape: Shape, lengths: Lengths) -> bool:
    """Whether `shape` has the `lengths`, where None stands for any length."""
    return len(shape) == len(lengths) and all(
        n is None or n == s for s, n in zip(shape, lengths)
    )
