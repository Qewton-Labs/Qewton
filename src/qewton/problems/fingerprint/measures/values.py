"""The samples a measurement draws, as tensors of one computing backend.

`SampledValues.draw` draws up to a number of samples of the array data of the
inputs and outputs of a task (`sides`). When they pair up, it draws instances, an
index per batch axes the outputs vary along, and each function the samples of
those instances; `Pairing` says which drawn sample of each function belongs to each
instance, so an input a_i pairs with every output u_ij at its index. Otherwise each
function draws its own samples.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from math import prod
from typing import Any, ClassVar

import numpy as np

from qewton.backends import (
    ComputingBackend,
    NumPyBackend,
    common_backend,
    resolve_backend,
)
from qewton.config import Float64
from qewton.config.axes import BatchAxes, FeatureAxes, GeometryAxes
from qewton.geometries import DiscreteGeometry
from qewton.problems.equations import Task
from qewton.problems.fingerprint.extractors import DataLayout, Discretization, Side, sides
from qewton.problems.fingerprint.measures.compute import Calculator
from qewton.problems.fingerprint.measures.requirement import Requirement

Entry = tuple[int, ...]  # a drawn sample: an index per batch axes of its data


@dataclass(frozen=True, eq=False)
class SampledFunction:
    """The drawn samples of the array data of one function.

    Each drawn sample is a tensor of shape (*points, components): the axes of its
    positions in the order of the coordinates of the function (see
    `DataLayout.geometry_axes`), then its components on one axis (1 for a
    scalar).

    Args:
        data: The array data.
        side: The side it is on.
        entries: The drawn samples, an index per batch axes of the data.
        tensors: One tensor per drawn sample.
        backend: The backend of the tensors.

    Attributes:
        data (DataLayout): The array data.
        side (Side): The side.
        entries (tuple of tuple of int): The drawn samples.
        tensors (tuple): One tensor per drawn sample.
        backend (type of ComputingBackend): The backend.
        name (str): The name of the function.
        count (int): The number of drawn samples.
        total (int): The number of samples of the data.
        stacked: The tensors along a first axis, (samples, *points, components);
            None if the drawn samples differ in their points.
        field (bool): Whether a sample holds values at several points.
        fixed (bool): Whether the drawn samples have the same points.
        grid (bool): Whether they lie on one grid of the same size.
        grid_axes (tuple of int): The axes of `stacked` along the grid.
        grid_shape (tuple of int): The points along each grid axis.
        neighbours (bool): Whether a grid axis has two or more points.
        components (int): The number of components.
        finite (bool): Whether every drawn value is finite.
        coordinates (tuple of numpy.ndarray or None): For each axes of the
            positions its points, one row each, scaled so that their longest side
            spans `EXTENT`; None if not known or the samples differ in their points.
        positions_known (bool): Whether `coordinates` are known.
        flat: Every drawn value, one row per point of every sample.
    """

    # The longest side of the points of an axes of positions, as `coordinates`
    # scales them.
    EXTENT: ClassVar[float] = 1.0

    data: DataLayout
    side: Side
    entries: tuple[Entry, ...]
    tensors: tuple[Any, ...]
    backend: type[ComputingBackend]

    @property
    def name(self) -> str:
        return str(self.data.function)

    @property
    def count(self) -> int:
        return len(self.entries)

    @property
    def total(self) -> int:
        return prod(_sizes(batch_axes(self.data)))

    @cached_property
    def stacked(self) -> Any:
        if len({tuple(t.shape) for t in self.tensors}) != 1:
            return None
        return self.backend.math.stack(list(self.tensors))

    @property
    def field(self) -> bool:
        return self.data.field

    @property
    def fixed(self) -> bool:
        return self.stacked is not None

    @property
    def grid(self) -> bool:
        return self.data.discretization is Discretization.GRID and self.fixed

    @property
    def grid_axes(self) -> tuple[int, ...]:
        return tuple(range(1, len(self.stacked.shape) - 1)) if self.grid else ()

    @property
    def grid_shape(self) -> tuple[int, ...]:
        return tuple(int(self.stacked.shape[axis]) for axis in self.grid_axes)

    @property
    def neighbours(self) -> bool:
        return any(size > 1 for size in self.grid_shape)

    @property
    def components(self) -> int:
        return int(self.tensors[0].shape[-1])

    @cached_property
    def finite(self) -> bool:
        math = self.backend.math
        return all(
            bool(self.backend.to_numpy(math.all(math.isfinite(t)))) for t in self.tensors
        )

    @cached_property
    def coordinates(self) -> tuple[np.ndarray, ...] | None:
        if not self.fixed:
            return None
        found = [_positions(axes) for axes in self.data.geometry_axes]
        if any(points is None for points in found):
            return None
        return tuple(self._scaled(points) for points in found)

    @property
    def positions_known(self) -> bool:
        return self.coordinates is not None

    def positions(self, points: np.ndarray) -> np.ndarray | None:
        """The positions of points of a sample.

        Args:
            points: Indices into the values of a sample, row-major over the point
                axes of `stacked`.

        Returns:
            numpy.ndarray or None: One row per point, the scaled positions of every
            axes of positions side by side; None if not known.
        """
        coordinates = self.coordinates
        if coordinates is None:
            return None
        indices = np.unravel_index(np.asarray(points), [len(c) for c in coordinates])
        return np.concatenate([c[i] for c, i in zip(coordinates, indices)], axis=1)

    @classmethod
    def _scaled(cls, points: np.ndarray) -> np.ndarray:
        # The points scaled so that their longest side spans EXTENT.
        low = points.min(axis=0)
        span = float((points.max(axis=0) - low).max())
        return (points - low) * (cls.EXTENT / span) if span > 0 else points - low

    @cached_property
    def flat(self) -> Any:
        math = self.backend.math
        rows = [math.reshape(t, (-1, self.components)) for t in self.tensors]
        return math.concatenate(rows, axis=0)


def _positions(axes: GeometryAxes) -> np.ndarray | None:
    # The points of axes of positions, one row each in the order of the values: those
    # of a discrete geometry, or the indices of a grid; None if not known.
    geometry = axes.geometry
    sizes = [dim.size for dim in axes.shape]
    if (
        isinstance(geometry, DiscreteGeometry)
        and geometry.discretization_points is not None
    ):
        points = np.asarray(geometry.discretization_points, dtype=float)
        return points.reshape(prod(sizes), -1)
    if len(sizes) == geometry.variable.dim and None not in sizes:
        return np.stack(np.unravel_index(np.arange(prod(sizes)), sizes), axis=1) * 1.0
    return None


def batch_axes(data: DataLayout) -> tuple[BatchAxes, ...]:
    """The batch axes of array data, in stored order.

    Args:
        data: The array data.

    Returns:
        tuple of BatchAxes: Its batch axes, bound to their sizes.
    """
    axes = data.layout.configuration.axes
    return tuple(a for a in axes if isinstance(a, BatchAxes))


def task_axes(task: Task) -> tuple[BatchAxes, ...]:
    """The batch axes of a task, in its order.

    Args:
        task: The task.

    Returns:
        tuple of BatchAxes: The copies its data binds, in order of first use.
    """
    instances = task.instances
    return tuple(instances.bound(batch) for batch in instances.batch_axes)


def _sizes(axes: Iterable[BatchAxes]) -> tuple[int, ...]:
    # The number of instances of each batch axes.
    return tuple(int(a.shape[0].size) for a in axes)


def draw_entries(sizes: tuple[int, ...], count: int, seed: int) -> tuple[Entry, ...]:
    """Up to `count` distinct entries of batch axes, drawn without replacement.

    Args:
        sizes: The number of instances of each batch axes.
        count: The most entries.
        seed: The seed of the draw.

    Returns:
        tuple of tuple of int: The entries, in order; every one if there are
        `count` or fewer.
    """
    if not sizes:
        return ((),)
    total = prod(sizes)
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(total, min(count, total), replace=False))
    return tuple(
        tuple(int(i) for i in entry) for entry in zip(*np.unravel_index(chosen, sizes))
    )


@dataclass(frozen=True)
class Pairing:
    """How the drawn samples of the inputs and outputs pair up.

    Args:
        axes: The batch axes the outputs vary along, in the order of the task.
        instances: The drawn instances, an index per batch axes in `axes`.
        rows: Each array data with the position among its drawn samples of its
            sample at each instance.

    Attributes:
        axes (tuple of BatchAxes): The batch axes.
        instances (tuple of tuple of int): The drawn instances.
        rows (dict): The rows of each array data.
        count (int): The number of drawn instances.
    """

    axes: tuple[BatchAxes, ...]
    instances: tuple[Entry, ...]
    rows: Mapping[DataLayout, tuple[int, ...]]

    @property
    def count(self) -> int:
        return len(self.instances)

    def rows_of(self, function: SampledFunction) -> tuple[int, ...]:
        """The position of the drawn sample of a function at each instance.

        Args:
            function: The sampled function.

        Returns:
            tuple of int: One position per instance.
        """
        return self.rows[function.data]

    @classmethod
    def unpaired(cls, found: Mapping[Side, tuple[DataLayout, ...]]) -> str | None:
        """Why the inputs and outputs do not pair up.

        Args:
            found: The array data of each side.

        Returns:
            str or None: The reason; None if they pair up: every output varies along
            the same batch axes, and every input along some of them.
        """
        inputs, outputs = found[Side.INPUTS], found[Side.OUTPUTS]
        if not outputs:
            return "no unknown has array observations"
        if not inputs:
            return "no varying given function has array data"
        if len({frozenset(map(id, batch_axes(d))) for d in outputs}) > 1:
            return "the observations vary along different batch axes"
        axes = set(map(id, batch_axes(outputs[0])))
        apart = [d for d in inputs if not set(map(id, batch_axes(d))) <= axes]
        if apart:
            names = ", ".join(str(d.function) for d in apart)
            return f"the data of {names} varies along batch axes the observations do not"
        return None

    @classmethod
    def draw(
        cls,
        found: Mapping[Side, tuple[DataLayout, ...]],
        order: tuple[BatchAxes, ...],
        count: int,
        seed: int,
    ) -> tuple[Pairing, dict[DataLayout, tuple[Entry, ...]]]:
        """Up to `count` instances the inputs and outputs pair up over, and the
        entries each array data draws for them; only if they pair up (`unpaired`).
        The instances are drawn over the batch axes in the order of the task, so the
        order in which the data stores them does not change the draw.

        Args:
            found: The array data of each side.
            order: The bound batch axes of the task, in its order (`task_axes`).
            count: The most instances.
            seed: The seed of the draw.

        Returns:
            tuple: The pairing, and the entries of each array data.
        """
        outputs = batch_axes(found[Side.OUTPUTS][0])
        axes = tuple(a for a in order if any(a is b for b in outputs))
        instances = draw_entries(_sizes(axes), count, seed)
        entries, rows = {}, {}
        for data in (*found[Side.INPUTS], *found[Side.OUTPUTS]):
            places = [
                next(i for i, a in enumerate(axes) if a is b) for b in batch_axes(data)
            ]
            at = [tuple(instance[i] for i in places) for instance in instances]
            own = tuple(sorted(set(at)))
            position = {entry: i for i, entry in enumerate(own)}
            entries[data] = own
            rows[data] = tuple(position[entry] for entry in at)
        return cls(axes, instances, rows), entries


@dataclass(frozen=True, eq=False)
class SampledValues:
    """The samples a measurement drew from a task, as tensors of one backend.

    Args:
        functions: One per array data of the inputs and outputs.
        backend: The backend of the tensors.
        seed: The seed of the draw.
        limit: The most samples drawn of each.
        pairing: How inputs and outputs pair up; None if they do not.
        unpaired: Why they do not pair up; None if they do.

    Attributes:
        functions (tuple of SampledFunction): The sampled functions.
        backend (type of ComputingBackend): The backend.
        seed (int): The seed.
        limit (int): The most samples drawn of each.
        pairing (Pairing or None): The pairing.
        unpaired (str or None): Why there is none.
        calc (Calculator): The calculator of the backend.
        count (int): The samples the measures use: the drawn instances if inputs
            and outputs pair up, else the fewest drawn of any function; 0 without
            functions.
    """

    functions: tuple[SampledFunction, ...]
    backend: type[ComputingBackend]
    seed: int
    limit: int
    pairing: Pairing | None
    unpaired: str | None

    @classmethod
    def draw(
        cls,
        task: Task,
        count: int,
        seed: int = 0,
        backend: type[ComputingBackend] | None = None,
    ) -> SampledValues:
        """Up to `count` samples of the array data of the inputs and outputs of a
        task.

        Args:
            task: The task.
            count: The most samples, or instances if inputs and outputs pair up.
            seed: The seed of the draw.
            backend: The backend of the tensors; by default that of the data,
                numpy if the functions use different ones.

        Returns:
            SampledValues: The drawn samples.
        """
        found = sides(task)
        unpaired = Pairing.unpaired(found)
        pairing, entries = (
            (None, {}) if unpaired else Pairing.draw(found, task_axes(task), count, seed)
        )
        drawn = {
            (side, data): entries.get(data)
            or draw_entries(_sizes(batch_axes(data)), count, seed)
            for side, each in found.items()
            for data in each
        }
        raw = {key: [_read(key[1], e) for e in at] for key, at in drawn.items()}
        chosen = backend or common_backend(_backend_of(r[0]) for r in raw.values())
        functions = tuple(
            SampledFunction(
                data,
                side,
                drawn[side, data],
                tuple(_tensor(data, s, chosen) for s in raw[side, data]),
                chosen,
            )
            for (side, data) in raw
        )
        return cls(functions, chosen, seed, count, pairing, unpaired)

    @cached_property
    def calc(self) -> Calculator:
        return Calculator(self.backend)

    @property
    def count(self) -> int:
        if self.pairing is not None:
            return self.pairing.count
        return min((f.count for f in self.functions), default=0)

    def side(self, side: Side) -> tuple[SampledFunction, ...]:
        """The sampled functions of one side.

        Args:
            side: The side.

        Returns:
            tuple of SampledFunction: Its functions, in order.
        """
        return tuple(f for f in self.functions if f.side is side)

    def select(
        self, requirement: Requirement = Requirement(), side: Side | None = None
    ) -> tuple[SampledFunction, ...]:
        """The sampled functions that meet a requirement.

        Args:
            requirement: The requirement; by default finite values.
            side: The side; both if None.

        Returns:
            tuple of SampledFunction: Those of the side that meet it.
        """
        chosen = self.functions if side is None else self.side(side)
        return tuple(f for f in chosen if requirement.met_by(f))


def _read(data: DataLayout, entry: Entry) -> Any:
    # The values of one sample: the entry at the batch axes, every position and
    # component.
    batch = iter(entry)
    index = tuple(
        next(batch) if isinstance(axes, BatchAxes) else slice(None)
        for axes in data.layout.configuration.axes
        for _ in axes.shape
    )
    return data.data.values.sample(index)


def _backend_of(sample: Any) -> type[ComputingBackend]:
    # The backend of a sample as read; numpy for numbers in nested lists.
    try:
        return resolve_backend(sample)
    except ValueError:
        return NumPyBackend


def _tensor(data: DataLayout, sample: Any, backend: type[ComputingBackend]) -> Any:
    # A sample as a tensor of (*points, components): its axes of positions in the
    # order of `data.geometry_axes`, then its components on one axis. A sample of
    # another backend reaches `backend` as numpy, converted by its own backend.
    source = _backend_of(sample)
    if source is not backend:
        sample = source.to_numpy(sample)
    tensor = backend.build_tensor(sample, Float64)
    dims, start = [], 0
    for axes in data.layout.configuration.axes:
        if not isinstance(axes, BatchAxes):
            dims.append((axes, tuple(range(start, start + len(axes.shape)))))
            start += len(axes.shape)
    points = [
        d
        for wanted in data.geometry_axes
        for axes, at in dims
        if axes is wanted
        for d in at
    ]
    components = [d for axes, at in dims if isinstance(axes, FeatureAxes) for d in at]
    order = (*points, *components)
    tensor = backend.math.moveaxis(tensor, order, tuple(range(len(order))))
    shape = tuple(tensor.shape[: len(points)]) + (prod(tensor.shape[len(points) :]),)
    return backend.math.reshape(tensor, shape)
