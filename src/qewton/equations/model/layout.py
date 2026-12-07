"""layout: how the values of a function are laid out in an array, read from its shape.

A sample of a function u : x → ℝ^c is one of

    one value   shape (c,)                  u has no inputs, or is constant per sample
    a grid      shape (n_1, ..., n_d, c)    one array axis per component of x
    points      shape (n, c)                a list of n points of x

and for a function of several coordinates, x and t, one such block per coordinate
in the order of its inputs: (n, n_t, c) holds n points of x at each of n_t times.
A coordinate of one dimension has one axis either way and reads as a grid, since
data along a line is stored in order. A scalar output (c is no axis) may keep a
trailing axis of length 1.

Data stored in another order, (n_t, n, c), says so by a `DataConfiguration`
(`FunctionData(..., config=...)`, see `axes.py`): it names the axes of each
coordinate and of the components, and its geometries say where the values sit.
Without one, a function of several coordinates is read in the order of its inputs,
and the analysis notes that.

Whether the points are the same in every sample, and where they are, the shapes do
not tell. A set with a discrete geometry does: if the samples lie on one, a sample
has the shape of the geometry's points, (n_1, ..., n_d) for a grid and (n,) for the
nodes of a mesh or a point cloud, and its values sit at those points. A set has a
discrete geometry if it was made from one (`domain(mesh)`) or the task gives it one
(`fixed={Omega: mesh}`, see `Task.geometry_of`).

`SampleReader` (see `readers.py`) reads the shapes into a `SampleLayout`; tasks use
it to check data when it is given, and the analysis to describe it
(`analysis/layouts.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any

import numpy as np

from qewton.backends import ComputingBackend
from qewton.config.variables import Variable
from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import SetNode, Shape
from qewton.equations.model.axes import (
    CoordinateAxes,
    Discretization,
    GridSpacing,
    UnreadableShape,
)
from qewton.equations.model.batches import Instances
from qewton.equations.model.readings import SampleReading
from qewton.equations.model.samples import Samples
from qewton.geometries.base import Structure

# The units of sizes in bytes, each a thousand times the one before.
BYTE_UNITS = ("kB", "MB", "GB")
BYTES_PER_UNIT = 1000


@dataclass(frozen=True)
class SampleLayout:
    """How the samples of one function are laid out.

    `reading` says which axis of a stored sample holds what and where the values
    sit (see `readings.py`). `sizes` holds the point layout of a sample, its shape
    without the output components, with the coordinates in the order of the
    function's inputs: one per distinct shape, so more than one if the samples
    differ. `components` is the number of output components of one point (1 for a
    scalar).

    `batch_shape` holds the number of instances along each batch axis of the data,
    in stored order (() for a single value), and `batch` the task's batch axes they
    are, None until the analysis matched them (see `model/batches.py`).
    """

    function: FunctionSymbol
    samples: Samples
    reading: SampleReading
    sizes: frozenset[Shape]
    components: int = 1
    batch_shape: Shape = ()
    batch: tuple[Variable, ...] | None = None

    @property
    def name(self) -> str:
        return self.function.name

    @property
    def discretization(self) -> Discretization:
        """How one sample is laid out: one value, a grid or points."""
        return self.reading.discretization

    @property
    def structure(self) -> Structure | None:
        """How the points the values sit at are connected, None if where they are
        is not known."""
        return self.reading.structure

    @property
    def on(self) -> SetNode | None:
        """The set whose points the values sit at, if known."""
        return self.reading.on

    @property
    def count(self) -> int:
        """The number of instances: of entries along all batch axes, 1 for a single
        value."""
        return prod(self.batch_shape)

    @property
    def instances(self) -> Instances:
        """The instances of the data, an index per batch axis in stored order; the
        axes are named batch_1, ... until the analysis matched them."""
        axes = self.batch
        if axes is None:
            axes = tuple(
                Variable(f"batch_{i + 1}", dim=1) for i in range(len(self.batch_shape))
            )
        return Instances(axes, self.batch_shape)

    @property
    def field(self) -> bool:
        """Whether a sample is a function over points, not one value."""
        return self.discretization is not Discretization.VALUES

    @property
    def varies(self) -> bool:
        """Whether the samples differ in their number of points."""
        return len(self.sizes) > 1

    @property
    def placed(self) -> bool:
        """Whether the values sit at the points of a geometry."""
        return self.structure is not None

    @property
    def positions_known(self) -> bool:
        """Whether the positions of the points are known: from a geometry, or as a
        grid, whose points are its array indices."""
        return self.reading.positions_known

    def coordinate_axes(self) -> tuple[CoordinateAxes, ...] | None:
        """The axes of one sample along each coordinate of the function, in the order
        of its inputs, with their lengths and the geometry the values sit at where it
        is known. None for one value per sample, for samples of different sizes, and
        for points of several coordinates read without a configuration or a
        geometry, whose split between the coordinates is not known."""
        if not self.field or self.varies:
            return None
        (size,) = self.sizes
        return self.reading.coordinate_axes(size)

    @property
    def spacing(self) -> GridSpacing | None:
        """How the grid axes of a sample are spaced, the worst along any coordinate;
        None if the values lie on no grid along any of them."""
        return GridSpacing.worst(
            axes.spacing  # type: ignore[misc]
            for axes in self.coordinate_axes() or ()
            if axes.spacing is not None
        )

    def positions(self) -> tuple[np.ndarray, ...] | None:
        """The points of a sample along each coordinate, in the order of the inputs,
        one row each in the order of the values (see `CoordinateAxes.positions`);
        None if the positions along a coordinate are not known, or there are no
        coordinate axes (see `coordinate_axes`)."""
        axes = self.coordinate_axes()
        if axes is None:
            return None
        found = tuple(a.positions() for a in axes)
        return None if any(p is None for p in found) else found  # type: ignore[return-value]

    @property
    def point_counts(self) -> tuple[int, ...]:
        """The number of points of a sample, for each distinct layout, ascending."""
        return tuple(sorted(prod(size) for size in self.sizes))

    def tensor(self, index: tuple[int, ...], backend: type[ComputingBackend]) -> Any:
        """The instance at `index`, one index per batch axis in stored order (() for
        a single value), as a tensor of `backend` of shape (*points, components):
        its point layout along the coordinates in the order of the inputs, then one
        axis of the output components (1 for a scalar). One value at each point of
        a function with several components is that value in every component. Raises
        UnreadableShape if the instance fits none of the point layouts."""
        found = self.samples.tensor(index if index else 0, backend)
        return self._shaped(self.reading.arrange(found, backend.math), backend)

    def _shaped(self, tensor: Any, backend: type[ComputingBackend]) -> Any:
        """`tensor`, one arranged instance, as (*points, components)."""
        math = backend.math
        shape = tuple(int(n) for n in tensor.shape)
        for size in sorted(self.sizes, key=len, reverse=True):
            if shape[: len(size)] != size:
                continue
            rest = prod(shape[len(size) :])
            if rest == self.components:
                return math.reshape(tensor, (*size, self.components))
            if rest == 1:
                column = math.reshape(tensor, (*size, 1))
                return math.concatenate([column] * self.components, axis=-1)
        layouts = ", ".join(str(size) for size in sorted(self.sizes))
        raise UnreadableShape(
            f"An instance of {self.name} has shape {shape}, which is none of its point "
            f"layouts ({layouts}) followed by {self.components} components."
        )

    def where(self) -> str:
        """Where the values of a sample sit, as a phrase."""
        if not self.field:
            return "one value per sample"
        if self.varies:
            counts = self.point_counts
            span = f"{counts[0]} to {counts[-1]} points"
            return (
                f"grids of {span}" if self.discretization is Discretization.GRID else span
            )
        (size,) = self.sizes
        return self.reading.describe(size)

    def __str__(self) -> str:
        samples = self.samples
        size = _bytes(samples.nbytes)
        if size and not samples.nbytes_exact:
            size = "about " + size
        stored = "in memory" if samples.in_memory else "read on access"
        parts = [self._counted(), self.where(), f"{size} {stored}".strip()]
        if not samples.complete:
            parts.append(f"shapes from {len(samples.probed)} samples")
        return f"{self.name}: " + ", ".join(parts)

    def _counted(self) -> str:
        """The number of samples, with the batch axes they vary along if several."""
        text = f"{self.count} sample" + ("" if self.count == 1 else "s")
        if len(self.batch_shape) > 1:
            lengths = " × ".join(map(str, self.batch_shape))
            if self.batch is not None:
                text += f" ({lengths} over {', '.join(str(a.name) for a in self.batch)})"
            else:
                text += f" ({lengths})"
        return text


def _bytes(count: int | None) -> str:
    """A size in bytes as text, e.g. "4.1 MB"; "" if unknown."""
    if count is None:
        return ""
    if count < BYTES_PER_UNIT:
        return f"{count} B"
    size, unit = float(count), BYTE_UNITS[0]
    for unit in BYTE_UNITS:
        size /= BYTES_PER_UNIT
        if size < BYTES_PER_UNIT:
            break
    return f"{size:.1f} {unit}"
