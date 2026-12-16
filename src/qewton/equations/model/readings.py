"""readings: how the samples of a function read, once their shapes are known.

A `SampleReader` (see `readers.py`) reads each stored sample shape as a
`ShapeReading` and settles on one `SampleReading` for all samples of a function,
which its `SampleLayout` keeps. The kind of reading says which stored axis holds
what and where the values sit:

    ConfiguredReading   a DataConfiguration names every axis (see `axes.py`)
    InputOrderReading   the axes are read in the order of the function's inputs,
                        the components last; positions are known only for a grid
    PlacedReading       read so, with the values at the points of the discrete
                        geometry of the set the samples lie on
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from math import prod
from typing import Any

from qewton.config.variables import Variable
from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import SetNode, Shape
from qewton.equations.model.axes import CoordinateAxes, Discretization, SampleAxes
from qewton.geometries.base import DiscreteGeometry, Structure


@dataclass(frozen=True)
class ShapeReading:
    """How one stored sample shape reads: as one value, a grid or points
    (`discretization`), with the point layout `size`, its lengths along the
    coordinates in the order of the inputs, and whether its values sit at the
    points of the discrete geometry of the set the samples lie on (`placed`)."""

    discretization: Discretization
    size: Shape
    placed: bool = False


@dataclass(frozen=True)
class SampleReading(ABC):
    """How the samples of one function read: which stored axis holds what, and
    where their values sit.

    `unplaced` pairs each coordinate along which the set the samples lie on has a
    discrete geometry whose points the values do not sit at with the shape of those
    points.
    """

    unplaced: tuple[tuple[Variable, Shape], ...] = field(default=(), kw_only=True)

    @property
    @abstractmethod
    def discretization(self) -> Discretization:
        """How one sample is laid out: one value, a grid or points."""

    @property
    def structure(self) -> Structure | None:
        """How the points the values sit at are connected; None if where they are
        is not known."""
        return None

    @property
    def on(self) -> SetNode | None:
        """The set whose points the values sit at; None if not known."""
        return None

    @property
    def positions_known(self) -> bool:
        """Whether the positions of the points are known: from a geometry, or as a
        grid, whose points are its array indices."""
        return self.discretization is Discretization.GRID

    @property
    def placed_coordinates(self) -> frozenset[Variable]:
        """The coordinates along which the values sit at the points of a
        geometry."""
        return frozenset()

    @property
    def assumes_input_order(self) -> bool:
        """Whether the axes are taken to be in the order of the inputs without
        anything saying so."""
        return False

    @abstractmethod
    def coordinate_axes(self, size: Shape) -> tuple[CoordinateAxes, ...] | None:
        """The axes of a sample with point layout `size` along each coordinate of
        the function, in the order of its inputs, with their lengths and the
        geometry the values sit at where it is known. None where the split of
        `size` between the coordinates is not known."""

    @abstractmethod
    def describe(self, size: Shape) -> str:
        """Where the values of a sample with point layout `size` sit, as a
        phrase."""

    def arrange(self, tensor: Any, math: Any) -> Any:  # pylint: disable=unused-argument
        """`tensor`, one instance, with its coordinate axes in the order of the
        inputs and its components last; `math` is the math of its backend."""
        return tensor


@dataclass(frozen=True)
class ConfiguredReading(SampleReading):
    """Samples whose axes a DataConfiguration names (see `SampleAxes`); `on` is the
    set they lie on, kept where every coordinate sits at the points of a
    geometry."""

    axes: SampleAxes
    placed_on: SetNode | None = None

    @property
    def discretization(self) -> Discretization:
        return self.axes.discretization

    @property
    def structure(self) -> Structure | None:
        return self.axes.structure

    @property
    def on(self) -> SetNode | None:
        return self.placed_on if self.structure is not None else None

    @property
    def positions_known(self) -> bool:
        return self.axes.positions_known

    @property
    def placed_coordinates(self) -> frozenset[Variable]:
        return self.axes.placed

    def coordinate_axes(self, size: Shape) -> tuple[CoordinateAxes, ...] | None:
        coordinates = self.axes.coordinates
        if sum(len(c.shape) for c in coordinates) != len(size):
            return None
        return tuple(
            replace(axes, shape=part)
            for axes, part in zip(coordinates, self.axes.split(size))
        )

    def describe(self, size: Shape) -> str:
        return self.axes.describe(size)

    def arrange(self, tensor: Any, math: Any) -> Any:
        return self.axes.arrange(tensor, math)


@dataclass(frozen=True)
class InputOrderReading(SampleReading):
    """Samples of `function` read in the order of its inputs, the components last,
    laid out as `kind` says; where the values sit is not known."""

    function: FunctionSymbol
    kind: Discretization

    @property
    def discretization(self) -> Discretization:
        return self.kind

    @property
    def assumes_input_order(self) -> bool:
        return len(self.function.coordinates()) > 1

    def coordinate_axes(self, size: Shape) -> tuple[CoordinateAxes, ...] | None:
        coordinates = self.function.coordinates()
        if self.kind is Discretization.GRID:
            found = [CoordinateAxes(c, (), Discretization.GRID) for c in coordinates]
            counts = [c.dim for c in coordinates]
        elif len(coordinates) == 1:
            found = [CoordinateAxes(coordinates[0], (), Discretization.POINTS)]
            counts = [len(size)]
        else:
            return None
        return _sized(found, counts, size)

    def describe(self, size: Shape) -> str:
        if self.kind is Discretization.GRID and len(size) == 1:
            return f"a grid of {size[0]} points"
        if self.kind is Discretization.GRID:
            return f"a {' × '.join(map(str, size))} grid"
        return f"{prod(size)} points"


@dataclass(frozen=True)
class PlacedReading(InputOrderReading):
    """Samples read in the order of the inputs whose values sit at the points of
    the discrete geometry of the set `placed_on`, connected as `connected`.
    `geometries` holds the discrete geometry of each coordinate of the function,
    in the order of its inputs, where the set gives one per coordinate; ()
    otherwise."""

    placed_on: SetNode
    connected: Structure
    geometries: tuple[DiscreteGeometry, ...] = ()

    @property
    def structure(self) -> Structure | None:
        return self.connected

    @property
    def on(self) -> SetNode | None:
        return self.placed_on

    @property
    def positions_known(self) -> bool:
        return True

    @property
    def placed_coordinates(self) -> frozenset[Variable]:
        return frozenset(self.function.coordinates())

    @property
    def assumes_input_order(self) -> bool:
        return False

    def coordinate_axes(self, size: Shape) -> tuple[CoordinateAxes, ...] | None:
        if not self.geometries:
            return super().coordinate_axes(size)
        found = [
            CoordinateAxes(c, (), Discretization.POINTS).placed_at(g)
            for c, g in zip(self.function.coordinates(), self.geometries)
        ]
        return _sized(found, [len(g.shape) for g in self.geometries], size)

    def describe(self, size: Shape) -> str:
        what = self.kind.points_named(self.connected)
        return f"the {prod(size)} {what} of {self.placed_on}"


def _sized(
    found: list[CoordinateAxes], counts: list[int], size: Shape
) -> tuple[CoordinateAxes, ...] | None:
    """`found` with the lengths of `size`, `counts[i]` of them for the i-th; None
    if they do not add up to `size`."""
    if sum(counts) != len(size):
        return None
    starts = [sum(counts[:i]) for i in range(len(counts))]
    return tuple(
        replace(axes, shape=size[start : start + count])
        for axes, start, count in zip(found, starts, counts)
    )
