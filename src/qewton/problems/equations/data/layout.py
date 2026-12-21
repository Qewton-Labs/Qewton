"""`Layout`: which axis of the array data of a function holds what.

The data of a function, say u of x and t, is stored in blocks of axes:

    batch       one block per BatchAxes: the instances
    positions   one block per input coordinate the data varies in: the points of
                the discrete geometry of the set the data lies on, else a list of
                points (one axis) or a grid (one axis per component); or one list
                of points of all coordinates without a discrete geometry together,
                scattered points (x_i, t_i)
    components  the output, always with axes of its own: (1,) for a scalar, (3,)
                for a vector, (2, 2) for a matrix

A coordinate the set fixes, as t on Omega × {t = 0}, has no block. Without a
DataConfiguration the positions follow the order of the function's inputs, as
[B, x, t, u]; `Layout.order_assumed` says whether the sizes fit another order as
well, as [B, t, x, u] does when both are open. A configuration gives the stored
order itself and names what each axes holds: a BatchAxes by itself, a GeometryAxes
by the coordinates of its geometry, the FeatureAxes as the components. Exactly one
reading must fit the shapes of the data, in the number of axes and in every known
size.
"""

from __future__ import annotations

import functools
import itertools
import operator
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property

from qewton.config.axes import Axes, BatchAxes, FeatureAxes, GeometryAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.matching import Matching
from qewton.config.variables import Variable
from qewton.geometries import DiscreteGeometry, Geometry, PlaceholderGeometry
from qewton.problems.equations.data.instances import Instances
from qewton.problems.equations.expressions import FunctionSymbol
from qewton.problems.equations.geometry import SetNode, coordinates_text, geometry_name

Shape = tuple[int, ...]
# The axes that may stand at one place of the stored data, e.g. a list of points
# or a grid of x.
Slot = tuple[Axes, ...]


@dataclass(frozen=True, eq=False)
class Layout:
    """The axes of the array data of a function, bound to the sizes of the data.

    Args:
        function: The function.
        shapes: The distinct shapes of the data (see `Samples.shapes`).
        instances: The batch axes of the task, which the data binds.
        batch: The batch axes of the data, first in stored order; only without
            `config`.
        on: The set the data lies on; None for anywhere in the inputs.
        config: The axes of the stored data in stored order.

    Attributes:
        function (FunctionSymbol): The function.
        shapes (frozenset of tuple of int): The shapes of the data.
        instances (Instances): The batch axes of the task.
        batch (tuple of BatchAxes): The batch axes given without `config`.
        on (SetNode or None): The set the data lies on.
        config (DataConfiguration or None): The configuration given.
        coordinates (tuple of Variable): The input coordinates the data varies in,
            in input order: those of the function, without those `on` fixes.
        configuration (DataConfiguration): The axes of the data in stored order,
            bound to its sizes; None for a size that differs between samples.
        order_assumed (bool): Whether the positions follow the order of the
            function's inputs although the sizes fit another order as well.

    Raises:
        ValueError: If `on` or `config` does not fit the function, or no reading or
            several fit the shapes.
        TypeError: For axes of `config` of unknown kind or an ellipsis.
        DataConfigMismatchError: If the number of instances contradicts other data
            on the same BatchAxes.
    """

    function: FunctionSymbol
    shapes: frozenset[Shape]
    instances: Instances
    batch: tuple[BatchAxes, ...] = ()
    on: SetNode | None = None
    config: DataConfiguration | None = None
    configuration: DataConfiguration = field(init=False)
    order_assumed: bool = field(init=False)

    def __post_init__(self):
        arrangements = self._arrangements()
        fitting = _fitting(arrangements, self.shapes)
        if len(fitting) != 1:
            raise ValueError(self._misfit(arrangements, fitting))
        assumed = self.config is None and any(
            _fitting([order], self.shapes) for order in self._orders(arrangements[0])
        )
        (configuration,) = fitting
        self._bind(configuration, _common_shape(self.shapes))
        object.__setattr__(self, "configuration", configuration)
        object.__setattr__(self, "order_assumed", assumed)

    def _bind(self, configuration: DataConfiguration, shape: tuple) -> None:
        # Give the axes of the reading the sizes of the data: the batch axes, which
        # other data of the task may share, through the instances; the other axes
        # are the reading's own.
        origin = f"the data of {self.function}"
        sizes = iter(shape)
        for axes in configuration.axes:
            found = tuple(next(sizes) for _ in axes.shape)
            if isinstance(axes, BatchAxes):
                self.instances.bind(axes, found, origin)
                continue
            for dim, size in zip(axes.shape, found):
                if size is not None:
                    dim.update_size(int(size))

    @cached_property
    def coordinates(self) -> tuple[Variable, ...]:
        inputs = self.function.inputs
        found = [q.quantity for q in inputs.quantities] if inputs is not None else []
        if self.on is None:
            return tuple(found)
        foreign = set(self.on.coordinates) - set(found)
        if foreign:
            raise ValueError(
                f"The data of {self.function} lies on {self.on}, which lives in "
                f"{coordinates_text(foreign)}; {self.function} does not depend on "
                f"{'it' if len(foreign) == 1 else 'them'}."
            )
        return tuple(c for c in found if c not in self.on.sliced_coordinates)

    def __str__(self) -> str:
        """The axes with their sizes, e.g. "[batch: 100, x: 4, t: 10, components:
        1]", and whether their order is assumed."""
        text = _axes_text(self.configuration)
        return f"{text} (order of the inputs assumed)" if self.order_assumed else text

    # region: Readings

    def _arrangements(self) -> list[list[Slot]]:
        # The ways the data may be stored, each a slot per place.
        if self.config is not None:
            return [self._configured_slots()]
        batch = [(self.instances.bound(b),) for b in self.batch]
        features = [(FeatureAxes(self.function.variable),)]
        blocks = [self._position_options(c) for c in self.coordinates]
        found = [batch + blocks + features]
        if len(blocks) > 1 and all(
            self._set_geometry(c) is None for c in self.coordinates
        ):
            found.append(batch + [(_scattered(self.coordinates),)] + features)
        return found

    def _orders(self, arrangement: list[Slot]) -> Iterator[list[Slot]]:
        # The arrangement in input order with its positions in every other order.
        start, end = len(self.batch), len(arrangement) - 1
        blocks = arrangement[start:end]
        for order in itertools.permutations(blocks):
            if list(order) != blocks:
                yield arrangement[:start] + list(order) + arrangement[end:]

    def _position_options(self, coordinate: Variable) -> Slot:
        # The block of a coordinate: the points of the set's discrete geometry, else
        # a list of points or a grid.
        geometry = self._set_geometry(coordinate)
        if geometry is not None:
            return (GeometryAxes(geometry),)
        points = _open_axes(coordinate, 1)
        if coordinate.dim == 1:
            return (points,)
        return (points, _open_axes(coordinate, coordinate.dim))

    def _set_geometry(self, coordinate: Variable) -> DiscreteGeometry | None:
        # The discrete geometry of the factor of `on` that lives in `coordinate`.
        factor = self.on.factor_along(coordinate) if self.on is not None else None
        return factor.discrete_geometry if factor is not None else None

    def _misfit(self, arrangements: list[list[Slot]], fitting: list) -> str:
        # Why no reading or several fit the shapes, with a hint where one helps.
        shapes = _shapes_text(self.shapes)
        if fitting:
            readings = " or as ".join(_axes_text(c) for c in fitting)
            return (
                f"The data of {self.function} of {shapes} can be read as {readings}; "
                "give a DataConfiguration that names its axes."
            )
        readings = [_axes_text(c) for c in _readings(arrangements)]
        fits = "does not fit" if len(readings) == 1 else "fits none of"
        message = (
            f"The data of {self.function} has {shapes}, which {fits} "
            f"{', '.join(readings)}."
        )
        padded = frozenset((*shape, 1) for shape in self.shapes)
        if self.function.variable.shape == (1,) and _fitting(arrangements, padded):
            message += (
                " A scalar keeps an axis of length 1 for its component: "
                "values[..., None]."
            )
        if self.config is None:
            order = next(
                (o for o in self._orders(arrangements[0]) if _fitting([o], self.shapes)),
                None,
            )
            if order is not None:
                names = ", ".join(slot[0].label for slot in order[len(self.batch) : -1])
                message += (
                    f" It fits the order {names}; give a DataConfiguration that names "
                    "its axes in stored order."
                )
        return message

    # endregion

    # region: Configured readings

    def _configured_slots(self) -> list[Slot]:
        # The slots of the axes of `config`, each checked against the function.
        slots = []
        for axes in self.config.axes:
            build = self._slot_builders.get(type(axes))
            if build is None:
                raise TypeError(
                    f"The configuration of the data of {self.function} has "
                    f"{type(axes).__name__}; it names every axis with a BatchAxes, a "
                    "GeometryAxes or the FeatureAxes."
                )
            slots.append(build(self, axes))
        self._check_coverage(slots)
        return slots

    def _batch_slot(self, axes: BatchAxes) -> Slot:
        return (self.instances.bound(axes),)

    def _feature_slot(self, axes: FeatureAxes) -> Slot:
        expected = FeatureAxes(self.function.variable)
        if not Matching().compatible(expected, axes):
            variable = self.function.variable
            raise ValueError(
                f"The FeatureAxes {_axes_text(DataConfiguration(axes))} of the data of "
                f"{self.function} do not fit its output of shape {variable.shape}; use "
                f"FeatureAxes(variable) with the Variable {variable.name!r} of "
                f"{self.function}."
            )
        return (expected,)

    def _geometry_slot(self, axes: GeometryAxes) -> Slot:
        coordinates = self._coordinates_named(axes)
        is_open = any(dim.is_ellipsis for dim in axes.shape)
        if len(coordinates) > 1:
            return (_scattered(coordinates) if is_open else _fresh(axes, axes.geometry),)
        (coordinate,) = coordinates
        geometry = self._set_geometry(coordinate)
        if geometry is not None:
            expected = GeometryAxes(geometry)
            if not Matching().compatible(expected, axes):
                raise ValueError(
                    f"The data of {self.function} places {coordinate.name} at "
                    f"{_points_text(axes)}, but {self.on} has {_points_text(expected)}."
                )
            return (expected,)
        if is_open:
            return self._position_options(coordinate)
        named = not _is_placeholder(axes)
        geometry = axes.geometry if named else PlaceholderGeometry(variable=coordinate)
        return (_fresh(axes, geometry),)

    def _coordinates_named(self, axes: GeometryAxes) -> tuple[Variable, ...]:
        # The coordinates the geometry of `axes` lives in; the only one of the data
        # for a geometry without a coordinate.
        if _is_placeholder(axes):
            if len(self.coordinates) != 1:
                raise ValueError(
                    f"The data of {self.function} varies in "
                    f"{coordinates_text(self.coordinates)}, so every GeometryAxes needs "
                    "the geometry of its coordinate, e.g. GeometryAxes(mesh)."
                )
            return self.coordinates
        variable = axes.geometry.variable
        found = tuple(dict.fromkeys(q.quantity for q in variable.quantities))
        foreign = [c for c in found if c not in self.coordinates]
        if foreign:
            raise ValueError(
                f"The configuration of the data of {self.function} has a GeometryAxes "
                f"of {coordinates_text(foreign)}, but the data varies in "
                f"{coordinates_text(self.coordinates) or 'no coordinate'}."
            )
        return found

    def _check_coverage(self, slots: list[Slot]) -> None:
        # Every coordinate the data varies in has one block, and the components one.
        held = [c for slot in slots for c in _coordinates_held(slot[0])]
        twice = {c for c in held if held.count(c) > 1}
        missing = [c for c in self.coordinates if c not in held]
        problems = []
        if twice:
            problems.append(f"names {coordinates_text(twice)} more than once")
        if missing:
            problems.append(f"has no GeometryAxes of {coordinates_text(missing)}")
        if not any(isinstance(slot[0], FeatureAxes) for slot in slots):
            problems.append(
                "has no FeatureAxes for the components (a scalar keeps an axis of "
                "length 1)"
            )
        if problems:
            raise ValueError(
                f"The configuration of the data of {self.function} "
                f"{' and '.join(problems)}."
            )

    # The slot of each kind of axes of a configuration.
    _slot_builders = {
        BatchAxes: _batch_slot,
        FeatureAxes: _feature_slot,
        GeometryAxes: _geometry_slot,
    }

    # endregion


def _readings(arrangements: list[list[Slot]]) -> list[DataConfiguration]:
    # Every configuration the arrangements allow, one axes per slot.
    return [
        DataConfiguration(*choice)
        for arrangement in arrangements
        for choice in itertools.product(*arrangement)
    ]


def _fitting(
    arrangements: list[list[Slot]], shapes: frozenset[Shape]
) -> list[DataConfiguration]:
    # The readings that fit every shape in rank and in the known sizes of their
    # positions and components; the numbers of instances are checked by binding.
    return [c for c in _readings(arrangements) if all(_fits(c, s) for s in shapes)]


def _fits(configuration: DataConfiguration, shape: Shape) -> bool:
    places = [(axes, dim) for axes in configuration.axes for dim in axes.shape]
    return len(places) == len(shape) and all(
        isinstance(axes, BatchAxes) or dim.size is None or dim.size == size
        for (axes, dim), size in zip(places, shape)
    )


def _common_shape(shapes: frozenset[Shape]) -> tuple[int | None, ...]:
    # The shape of all samples: a size where they agree, None where they differ.
    columns = (set(sizes) for sizes in zip(*shapes))
    return tuple(column.pop() if len(column) == 1 else None for column in columns)


def _open_axes(variable: Variable, count: int) -> GeometryAxes:
    # Axes of `count` open sizes over the coordinates of `variable`.
    return GeometryAxes(PlaceholderGeometry(variable=variable, shape=(None,) * count))


def _scattered(coordinates: tuple[Variable, ...]) -> GeometryAxes:
    # One list of points of several coordinates together.
    return _open_axes(functools.reduce(operator.mul, coordinates), 1)


def _fresh(axes: GeometryAxes, geometry: Geometry) -> GeometryAxes:
    # New axes of `geometry` with the sizes of `axes`, so binding leaves `axes` as
    # given.
    return GeometryAxes(geometry, shape=tuple(dim.size for dim in axes.shape))


def _is_placeholder(axes: GeometryAxes) -> bool:
    variable = axes.geometry.variable
    return variable is None or variable.is_empty


def _coordinates_held(axes: Axes) -> tuple[Variable, ...]:
    if not isinstance(axes, GeometryAxes):
        return ()
    return tuple(q.quantity for q in axes.geometry.variable.quantities)


def _points_text(axes: GeometryAxes) -> str:
    sizes = _sizes_text(axes)
    if _is_placeholder(axes):
        return f"points ({sizes})"
    return f"the points of {geometry_name(axes.geometry)} ({sizes})"


def _sizes_text(axes: Axes) -> str:
    return "×".join("?" if dim.size is None else str(dim.size) for dim in axes.shape)


def _axes_text(configuration: DataConfiguration) -> str:
    return (
        "[" + ", ".join(f"{a.label}: {_sizes_text(a)}" for a in configuration.axes) + "]"
    )


def _shapes_text(shapes: frozenset[Shape]) -> str:
    if len(shapes) == 1:
        (shape,) = shapes
        return f"shape {shape}"
    return "shapes " + ", ".join(str(shape) for shape in sorted(shapes))
