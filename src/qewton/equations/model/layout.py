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
(`fixed={Omega: mesh}`).

`ShapeReader` reads the shapes; tasks use it to check data when it is given, and the
analysis to describe it (`analysis/layouts.py`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import prod
from typing import Any

from qewton.backends import ComputingBackend
from qewton.config.data_configurations.base import DataConfiguration
from qewton.config.variables import Variable
from qewton.equations.diagnostics import Diagnostic, error, info
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.expr.ops import Shape
from qewton.equations.geometry.coordinates import axes_text
from qewton.equations.geometry.sets import Domain, Product, SetNode
from qewton.equations.model.axes import (
    BatchRule,
    CoordinateAxes,
    Discretization,
    SampleAxes,
    UnreadableShape,
)
from qewton.equations.model.batches import Instances
from qewton.equations.model.samples import Samples
from qewton.geometries.base import DiscreteGeometry, Structure


@dataclass(frozen=True)
class PointLayout:
    """The points of a discrete geometry: their array `shape` (without the
    coordinate axis) and how they are connected."""

    shape: Shape
    structure: Structure

    @classmethod
    def of(
        cls, node: SetNode, meshes: Mapping[SetNode, object] | None = None
    ) -> PointLayout | None:
        """The points of the discrete geometry of `node`: the one `meshes` (a task's
        meshes) gives it, or else the one it was made from; for a product, its
        factors' points one after the other. None if it has no discrete geometry."""
        if isinstance(node, Product):
            parts = [cls.of(factor, meshes) for factor in node.factors]
            if any(part is None for part in parts):
                return None
            shape = tuple(n for part in parts for n in part.shape)  # type: ignore[union-attr]
            grid = all(part.structure is Structure.GRID for part in parts)  # type: ignore[union-attr]
            return cls(shape, Structure.GRID if grid else Structure.POINTS)
        geometry = cls._geometry(node, meshes)
        if geometry is None:
            return None
        return cls(tuple(int(n) for n in geometry.shape), geometry.structure)

    @classmethod
    def geometries(
        cls, node: SetNode, meshes: Mapping[SetNode, object] | None = None
    ) -> dict[Variable, DiscreteGeometry]:
        """The discrete geometry of each coordinate of `node` that has one: that of
        `node` itself, or for a product those of its factors."""
        if isinstance(node, Product):
            found: dict[Variable, DiscreteGeometry] = {}
            for factor in node.factors:
                found.update(cls.geometries(factor, meshes))
            return found
        geometry = cls._geometry(node, meshes)
        if geometry is None or len(node.axes) != 1:
            return {}
        (coordinate,) = node.axes
        return {coordinate: geometry}

    @staticmethod
    def _geometry(
        node: SetNode, meshes: Mapping[SetNode, object] | None
    ) -> DiscreteGeometry | None:
        """The discrete geometry `meshes` give `node`, or else the one it was made
        from; None if it has none."""
        geometry = (meshes or {}).get(node)
        if geometry is None and isinstance(node, Domain):
            geometry = node.geometry
        return geometry if isinstance(geometry, DiscreteGeometry) else None


@dataclass(frozen=True)
class SampleLayout:
    """How the samples of one function are laid out.

    `sizes` holds the point layout of a sample, its shape without the output
    components, with the coordinates in the order of the function's inputs: one per
    distinct shape, so more than one if the samples differ. `structure` says how the
    points the values sit at are connected, None if where they are is not known, and
    `on` is the set they lie on, if known. `components` is the number of output
    components of one point (1 for a scalar). `axes` says which axis of a stored
    sample holds what, if a DataConfiguration gave it; None for data read in the
    order of the inputs.

    `batch_shape` holds the number of instances along each batch axis of the data,
    in stored order (() for a single value), and `batch` the task's batch axes they
    are, None until the analysis matched them (see `model/batches.py`).
    `geometries` holds the discrete geometry of each coordinate of samples placed at
    the points of their set without a configuration, in the order of the inputs;
    () otherwise.
    """

    function: FunctionSymbol
    samples: Samples
    discretization: Discretization
    sizes: frozenset[Shape]
    on: SetNode | None = None
    structure: Structure | None = None
    components: int = 1
    axes: SampleAxes | None = None
    batch_shape: Shape = ()
    batch: tuple[Variable, ...] | None = None
    geometries: tuple[DiscreteGeometry, ...] = ()

    @property
    def name(self) -> str:
        return self.function.name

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
        if self.axes is not None:
            return self.axes.positions_known
        return self.placed or self.discretization is Discretization.GRID

    def coordinate_axes(self) -> tuple[CoordinateAxes, ...] | None:
        """The axes of one sample along each coordinate of the function, in the order
        of its inputs, with their lengths and the geometry the values sit at where it
        is known. None for one value per sample, for samples of different sizes, and
        for points of several coordinates read without a configuration or a
        geometry, whose split between the coordinates is not known."""
        if not self.field or self.varies:
            return None
        (size,) = self.sizes
        coordinates = self.function.coordinates()
        found: list[CoordinateAxes]
        if self.axes is not None:
            found = list(self.axes.coordinates)
            counts = [len(c.shape) for c in found]
        elif self.geometries:
            found = [
                CoordinateAxes(c, (), Discretization.POINTS).placed_at(g)
                for c, g in zip(coordinates, self.geometries)
            ]
            counts = [len(g.shape) for g in self.geometries]
        elif self.discretization is Discretization.GRID:
            found = [CoordinateAxes(c, (), Discretization.GRID) for c in coordinates]
            counts = [c.dim for c in coordinates]
        elif len(coordinates) == 1:
            found = [CoordinateAxes(coordinates[0], (), Discretization.POINTS)]
            counts = [len(size)]
        else:
            return None
        if sum(counts) != len(size):
            return None
        starts = [sum(counts[:i]) for i in range(len(counts))]
        return tuple(
            replace(axes, shape=size[start : start + count])
            for axes, start, count in zip(found, starts, counts)
        )

    @property
    def point_counts(self) -> tuple[int, ...]:
        """The number of points of a sample, for each distinct layout, ascending."""
        return tuple(sorted(prod(size) for size in self.sizes))

    def arrange(self, tensor: Any, math: Any) -> Any:
        """`tensor`, one instance, with its coordinate axes in the order of the
        inputs and its components last; `math` is the math of its backend."""
        return tensor if self.axes is None else self.axes.arrange(tensor, math)

    def tensor(self, index: tuple[int, ...], backend: type[ComputingBackend]) -> Any:
        """The instance at `index`, one index per batch axis in stored order (() for
        a single value), as a tensor of `backend` with its axes in reading order."""
        found = self.samples.tensor(index if index else 0, backend)
        return self.arrange(found, backend.math)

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
        if self.axes is not None:
            return self.axes.describe(size)
        return self._points(size)

    def _points(self, size: Shape) -> str:
        """Where the values of a sample with point layout `size` sit, read without a
        configuration."""
        if self.on is not None:
            what = {Structure.GRID: "grid points", Structure.MESH: "mesh nodes"}.get(
                self.structure, "points"  # type: ignore[arg-type]
            )
            return f"the {prod(size)} {what} of {self.on}"
        if self.discretization is Discretization.GRID and len(size) == 1:
            return f"a grid of {size[0]} points"
        if self.discretization is Discretization.GRID:
            return f"a {' × '.join(map(str, size))} grid"
        return f"{prod(size)} points"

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


@dataclass(frozen=True)
class _Reading:
    discretization: Discretization
    size: Shape
    placed: bool


class ShapeReader:
    """Reads the sample shapes of one function (see the module docstring).

    `output` is the function's output shape and `points` the point layout of the
    set its samples lie on, if that set has a discrete geometry. `axes` are the axes
    a DataConfiguration gives the samples, and `geometries` the discrete geometries
    of the coordinates of that set, which place what the configuration leaves open,
    or every coordinate of samples read without one; without axes, a sample is read
    in the order of the function's inputs.
    """

    def __init__(
        self,
        function: FunctionSymbol,
        output: Shape,
        points: PointLayout | None,
        axes: SampleAxes | None = None,
        geometries: Mapping[Variable, DiscreteGeometry] | None = None,
        rule: BatchRule = BatchRule.ONE,
    ) -> None:
        self.function = function
        self.output = output
        self.points = points
        self.axes = axes
        self.geometries = dict(geometries or {})
        self.rule = rule
        self.dims = [c.dim for c in function.coordinates()]

    @classmethod
    def of(
        cls,
        function: FunctionSymbol,
        output: Shape,
        on: SetNode | None,
        meshes: Mapping[SetNode, object] | None = None,
        config: DataConfiguration | None = None,
        rule: BatchRule = BatchRule.ONE,
    ) -> ShapeReader:
        """The reader of the samples of `function`, of output shape `output`, that
        lie on the set `on` (None if not known) of a task with `meshes`, stored as
        `config` says (in the order of the inputs if None); `rule` says how many
        batch axes they have (without a configuration one, unless none). Raises
        UnreadableShape if the configuration does not fit the function."""
        points = PointLayout.of(on, meshes) if on is not None else None
        geometries = PointLayout.geometries(on, meshes) if on is not None else {}
        axes = None if config is None else SampleAxes.of(config, function, output, rule)
        return cls(function, output, points, axes, geometries, rule)

    @property
    def stored(self) -> int:
        """The number of batch axes the data is stored with: one per BatchAxes of
        the configuration, without one a single axis unless there are none."""
        if self.axes is not None:
            return len(self.axes.batch)
        return 0 if self.rule is BatchRule.NONE else 1

    def batch_shape(self, samples: Samples) -> Shape:
        """The number of instances along each batch axis of `samples`, in stored
        order. Raises UnreadableShape if the configuration gives other numbers, or
        the entries differ in them."""
        try:
            shape = samples.batch_shape(self.stored)
        except ValueError as problem:
            raise UnreadableShape(
                f"The data of {self.function.name}: {problem}"
            ) from problem
        if self.axes is not None:
            self.axes.check_count(len(samples))
        return shape

    def readings(self, samples: Samples) -> dict[Shape, _Reading]:
        """How each distinct sample shape of `samples` reads. Raises UnreadableShape
        if one reads as nothing, or if the numbers of instances do not fit (see
        `batch_shape`)."""
        self.batch_shape(samples)
        return {shape: self.read(shape) for shape in samples.shapes}

    def placed(self, readings: Mapping[Shape, _Reading]) -> SampleAxes | None:
        """The axes of the configuration, with each coordinate it gives no discrete
        geometry placed at the points of the geometry of the set the samples lie on,
        if every sample has their shape along it; None without a configuration."""
        if self.axes is None:
            return None
        return self.axes.placed_on(self.geometries, [r.size for r in readings.values()])

    def layout(
        self, samples: Samples, on: SetNode | None
    ) -> tuple[SampleLayout | None, list[Diagnostic]]:
        """The layout of `samples` on the set `on`, or None with the error found.

        One value per instance of a function with inputs is noted (it is constant
        in each). Samples of several coordinates read without a configuration are
        noted too, since only the order of the inputs says which axes are which."""
        try:
            read = self.readings(samples)
            kind = self._kind(read)
            batch_shape = self.batch_shape(samples)
        except UnreadableShape as problem:
            return None, [error(str(problem), self.function)]
        axes = self.placed(read)
        structure = axes.structure if axes is not None else self._structure(read)
        layout = SampleLayout(
            self.function,
            samples,
            kind,
            frozenset(r.size for r in read.values()),
            on if structure is not None else None,
            structure,
            prod(self.output),
            axes,
            batch_shape,
            geometries=(
                self._placed_at() if axes is None and structure is not None else ()
            ),
        )
        return layout, self._notes(layout)

    def _placed_at(self) -> tuple[DiscreteGeometry, ...]:
        """The geometry of each coordinate of the function, in the order of its
        inputs, from the set the samples lie on; () if one has none."""
        found = [self.geometries.get(c) for c in self.function.coordinates()]
        return () if any(g is None for g in found) else tuple(found)  # type: ignore[misc]

    def _kind(self, readings: Mapping[Shape, _Reading]) -> Discretization:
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

    def _structure(self, readings: Mapping[Shape, _Reading]) -> Structure | None:
        """How the points of the set's geometry are connected, if every sample, read
        without a configuration, sits at them; None otherwise."""
        if self.points is None or not all(r.placed for r in readings.values()):
            return None
        return self.points.structure

    def _notes(self, layout: SampleLayout) -> list[Diagnostic]:
        """The notes on a layout: one value per instance of a function with inputs,
        and the axes of several coordinates read in the order of the inputs."""
        notes = []
        name = self.function.name
        if not layout.field and self.dims and layout.batch_shape:
            notes.append(
                info(
                    f"Each sample of {name} is one value: it is constant in each.",
                    self.function,
                )
            )
        if (
            layout.field
            and layout.axes is None
            and len(self.dims) > 1
            and not layout.placed
        ):
            order = ", ".join(str(c.name) for c in self.function.coordinates())
            notes.append(
                info(
                    f"The axes of the samples of {name} are read in the order of its "
                    f"inputs ({order}), the output components last; describe them "
                    "with a DataConfiguration, FunctionData(..., config=...), if they "
                    "are stored in another order.",
                    self.function,
                )
            )
        return notes

    def outside(self, layout: SampleLayout, on: SetNode | None) -> str | None:
        """Why the samples of `layout` do not sit at the points of the discrete
        geometry of the set `on` they lie on; None if they do, or it has none."""
        name = self.function.name
        if not layout.field:
            return None
        if layout.axes is None:
            if self.points is None or layout.placed:
                return None
            return (
                f"The samples of {name} do not sit at the points of the geometry of "
                f"{on}, which has shape {self.points.shape}; their positions are not "
                "known."
            )
        missed = [
            c
            for c in layout.axes.coordinates
            if c.geometry is None and c.coordinate in self.geometries
        ]
        if not missed:
            return None
        shapes = ", ".join(
            f"{c.coordinate.name}: {tuple(map(int, self.geometries[c.coordinate].shape))}"
            for c in missed
        )
        return (
            f"The samples of {name} do not sit at the points of the geometry of {on} "
            f"along {axes_text(c.coordinate for c in missed)}, which have shape "
            f"({shapes}); their positions there are not known."
        )

    def read(self, shape: Shape) -> _Reading:
        """How one sample shape reads; raises UnreadableShape if it reads as nothing.
        A single number fits any output shape: it is a constant in every component."""
        if self.axes is not None:
            body = self.axes.read(shape)
            placed = self.axes.structure is not None
            return _Reading(self.axes.discretization, body, placed)
        if shape == ():
            return _Reading(Discretization.VALUES, (), False)
        bodies = self._bodies(shape)
        for body in bodies:
            if not body:
                return _Reading(Discretization.VALUES, (), False)
            if self.points is not None and body == self.points.shape:
                grid = self.points.structure is Structure.GRID
                kind = Discretization.GRID if grid else Discretization.POINTS
                return _Reading(kind, body, True)
        for body in bodies:
            splits = self._splits(body, self.dims)
            if splits:
                # Several ways to read one shape: say points, which promises the least.
                grid = len(splits) == 1 and Discretization.POINTS not in splits[0]
                kind = Discretization.GRID if grid else Discretization.POINTS
                return _Reading(kind, body, False)
        raise UnreadableShape(self._expected(shape))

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

    @classmethod
    def _splits(cls, body: Shape, dims: list[int]) -> list[tuple[Discretization, ...]]:
        """Each way to read `body` as one block per coordinate: `dim` axes for a grid
        over it, one axis for a list of its points."""
        if not dims:
            return [()] if not body else []
        found = []
        dim, rest = dims[0], dims[1:]
        if len(body) >= dim:
            found += [(Discretization.GRID, *t) for t in cls._splits(body[dim:], rest)]
        if dim > 1 and body:
            found += [(Discretization.POINTS, *t) for t in cls._splits(body[1:], rest)]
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


_UNITS = ("kB", "MB", "GB")


def _bytes(count: int | None) -> str:
    """A size in bytes as text, e.g. "4.1 MB"; "" if unknown."""
    if count is None:
        return ""
    if count < 1000:
        return f"{count} B"
    size, unit = float(count), _UNITS[0]
    for unit in _UNITS:
        size /= 1000
        if size < 1000:
            break
    return f"{size:.1f} {unit}"
