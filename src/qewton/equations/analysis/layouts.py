"""layouts: how the samples of each function are laid out, read from their shapes.

A sample of a function u : x → ℝ^c is one of

    one value   shape (c,)                  u has no inputs, or is constant per sample
    a grid      shape (n_1, ..., n_d, c)    one array axis per component of x
    points      shape (n, c)                a list of n points of x

and for a function of several coordinates, x and t, one such block per coordinate
in the order of its inputs: (n, n_t, c) holds n points of x at each of n_t times.
A coordinate of one dimension has one axis either way and reads as a grid, since
data along a line is stored in order. A scalar output (c is no axis) may keep a
trailing axis of length 1.

Whether the points are the same in every sample, and where they are, the shapes do
not tell. A set with a discrete geometry does: if the samples lie on one (given in
`learn(on=...)`, or the set the function is evaluated on), a sample has the shape of
the geometry's points, (n_1, ..., n_d) for a grid and (n,) for the nodes of a mesh or
a point cloud, and its values sit at those points. A set has a discrete geometry if
it was made from one (`domain(mesh)`) or the task gives it one (`fixed={Omega: mesh}`).

Only `Samples` reads data, and only the shapes and sizes it can read without
loading everything; see `model/samples.py`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from math import prod

from qewton.equations.analysis.prepare.signatures import Signatures
from qewton.equations.diagnostics import Diagnostic, error, info, warning
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.expr.ops import Shape
from qewton.equations.geometry.sets import Domain, Product, SetNode
from qewton.equations.model.samples import Samples
from qewton.equations.model.task import LearnedMapping, Task
from qewton.geometries.base import DiscreteGeometry, Structure


class Discretization(Enum):
    """How one sample of a function is laid out: one value, values on a grid (an
    array axis per coordinate component), or values at a list of points."""

    VALUES = "one value per sample"
    GRID = "grid"
    POINTS = "points"


@dataclass(frozen=True)
class PointLayout:
    """The points of a discrete geometry: their array `shape` (without the
    coordinate axis) and how they are connected."""

    shape: Shape
    structure: Structure

    @classmethod
    def of(
        cls, node: SetNode, values: Mapping[object, object] | None = None
    ) -> PointLayout | None:
        """The points of the discrete geometry of `node`: the one it was made from,
        or the one `values` (a task's values) gives it; for a product, its factors'
        points one after the other. None if it has no discrete geometry."""
        if isinstance(node, Product):
            parts = [cls.of(factor, values) for factor in node.factors]
            if any(part is None for part in parts):
                return None
            shape = tuple(n for part in parts for n in part.shape)  # type: ignore[union-attr]
            grid = all(part.structure is Structure.GRID for part in parts)  # type: ignore[union-attr]
            return cls(shape, Structure.GRID if grid else Structure.POINTS)
        geometry = (values or {}).get(node)
        if geometry is None and isinstance(node, Domain):
            geometry = node.geometry
        if isinstance(geometry, DiscreteGeometry):
            return cls(tuple(int(n) for n in geometry.shape), geometry.structure)
        return None


@dataclass(frozen=True)
class SampleLayout:
    """How the samples of one function are laid out.

    `sizes` holds the point layout of a sample, its shape without the output
    components: one per distinct shape, so more than one if the samples differ.
    `on` is the set whose geometry's points the values sit at, and `structure` how
    those points are connected; both are None if where the points are is not known.
    """

    function: FunctionSymbol
    samples: Samples
    discretization: Discretization
    sizes: frozenset[Shape]
    on: SetNode | None = None
    structure: Structure | None = None

    @property
    def name(self) -> str:
        return self.function.name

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
        return self.on is not None

    @property
    def positions_known(self) -> bool:
        """Whether the positions of the points are known: from a geometry, or as a
        grid, whose points are its array indices."""
        return self.placed or self.discretization is Discretization.GRID

    @property
    def point_counts(self) -> tuple[int, ...]:
        """The number of points of a sample, for each distinct layout, ascending."""
        return tuple(sorted(prod(size) for size in self.sizes))

    def where(self) -> str:
        """Where the values of a sample sit, as a phrase."""
        if not self.field:
            return "one value per sample"
        counts = self.point_counts
        if self.varies:
            span = f"{counts[0]} to {counts[-1]} points"
            return (
                f"grids of {span}" if self.discretization is Discretization.GRID else span
            )
        if self.on is not None:
            what = {Structure.GRID: "grid points", Structure.MESH: "mesh nodes"}.get(
                self.structure, "points"  # type: ignore[arg-type]
            )
            return f"the {counts[0]} {what} of {self.on}"
        if self.discretization is Discretization.GRID:
            (size,) = self.sizes
            return f"a {' × '.join(map(str, size))} grid"
        return f"{counts[0]} points"

    def __str__(self) -> str:
        samples = self.samples
        size = _bytes(samples.nbytes)
        if size and not samples.nbytes_exact:
            size = "about " + size
        stored = "in memory" if samples.in_memory else "read on access"
        parts = [f"{len(samples)} samples", self.where(), f"{size} {stored}".strip()]
        if not samples.complete:
            parts.append(f"shapes from {len(samples.probed)} samples")
        return f"{self.name}: " + ", ".join(parts)


@dataclass(frozen=True)
class SampleLayouts:
    """The layout of every function with samples, and what the analysis noticed."""

    table: dict[FunctionSymbol, SampleLayout]
    diagnostics: tuple[Diagnostic, ...] = ()

    def __getitem__(self, function: FunctionSymbol) -> SampleLayout:
        return self.table[function]

    def __contains__(self, function: object) -> bool:
        return function in self.table

    def __iter__(self) -> Iterator[SampleLayout]:
        return iter(self.table.values())

    def __len__(self) -> int:
        return len(self.table)

    def sides(
        self, mapping: LearnedMapping
    ) -> tuple[list[SampleLayout], list[SampleLayout]]:
        """The layouts of the sampled inputs and of the sampled outputs of
        `mapping`, in its order."""
        inputs = [self.table[f] for f in mapping.inputs if f in self.table]
        outputs = [self.table[f] for f in mapping.outputs if f in self.table]
        return inputs, outputs

    @property
    def nbytes(self) -> int | None:
        """The size of all samples in bytes, None if a backend cannot tell."""
        sizes = [layout.samples.nbytes for layout in self]
        return None if any(s is None for s in sizes) else sum(sizes)  # type: ignore[arg-type]

    @property
    def read_on_access(self) -> tuple[SampleLayout, ...]:
        """The layouts of samples that are not held in memory."""
        return tuple(layout for layout in self if not layout.samples.in_memory)

    def __str__(self) -> str:
        return "\n".join(str(layout) for layout in self)


class _Unreadable(ValueError):
    """A sample shape that does not read as one value, a grid or points."""


@dataclass(frozen=True)
class _Reading:
    discretization: Discretization
    size: Shape
    placed: bool


class ShapeReader:
    """Reads the sample shapes of one function (see the module docstring).

    `output` is the function's output shape and `points` the point layout of the
    set its samples lie on, if that set has a discrete geometry.
    """

    def __init__(
        self, function: FunctionSymbol, output: Shape, points: PointLayout | None
    ) -> None:
        self.function = function
        self.output = output
        self.points = points
        self.dims = [c.dim for c in function.coordinates()]

    def layout(
        self, samples: Samples, on: SetNode | None
    ) -> tuple[SampleLayout | None, list[Diagnostic]]:
        """The layout of `samples` on the set `on`, or None with the error found."""
        try:
            read = {shape: self.read(shape) for shape in samples.shapes}
        except _Unreadable as problem:
            return None, [error(str(problem), self.function)]
        kinds = {r.discretization for r in read.values()}
        if len(kinds) > 1:
            shapes = ", ".join(str(s) for s in sorted(read))
            names = " and ".join(sorted(k.value for k in kinds))
            message = (
                f"The samples of {self.function.name} have shapes {shapes}, which "
                f"read as {names}."
            )
            return None, [error(message, self.function)]
        (kind,) = kinds
        sizes = frozenset(r.size for r in read.values())
        notes = []
        if kind is Discretization.VALUES and self.dims:
            notes.append(
                info(
                    f"Each sample of {self.function.name} is one value: it is "
                    "constant in each.",
                    self.function,
                )
            )
        if self.points is None or not all(r.placed for r in read.values()):
            return SampleLayout(self.function, samples, kind, sizes), notes
        structure = self.points.structure
        return SampleLayout(self.function, samples, kind, sizes, on, structure), notes

    def read(self, shape: Shape) -> _Reading:
        """How one sample shape reads; raises _Unreadable if it reads as nothing."""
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
        raise _Unreadable(self._expected(shape))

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


def build_sample_layouts(task: Task, table: Signatures) -> SampleLayouts:
    """The layout of the samples of every function of `task.mapping`.

    `table` gives the output shape of each function and the sets it is evaluated on.
    A function whose samples read as nothing is left out, with an error.
    """
    mapping = task.mapping
    if mapping is None:
        return SampleLayouts({})
    layouts: dict[FunctionSymbol, SampleLayout] = {}
    diagnostics: list[Diagnostic] = []
    for function, samples in mapping.samples.items():
        given = mapping.on.get(function)
        if given is not None:
            on, points = given, PointLayout.of(given, task.values)
        else:
            on, points = _placing_set(table, function, task)
        reader = ShapeReader(function, table[function].shape, points)
        layout, found = reader.layout(samples, on)
        diagnostics += found
        if layout is None:
            continue
        if points is not None and layout.field and not layout.placed:
            report = warning if given is not None else info
            diagnostics.append(
                report(
                    f"The samples of {layout.name} do not sit at the points of the "
                    f"geometry of {on}, which has shape {points.shape}; their "
                    "positions are not known.",
                    function,
                )
            )
        layouts[function] = layout
    return SampleLayouts(layouts, tuple(diagnostics))


def _placing_set(
    table: Signatures, function: FunctionSymbol, task: Task
) -> tuple[SetNode | None, PointLayout | None]:
    """The one full-dimensional set the function is evaluated on that has a discrete
    geometry, with its points; (None, None) if there is not exactly one."""
    found = [
        (s, points)
        for s in table[function].bulk
        if (points := PointLayout.of(s, task.values)) is not None
    ]
    return found[0] if len(found) == 1 else (None, None)


def _bytes(count: int | None) -> str:
    """A size in bytes as text, e.g. "4.1 MB"; "" if unknown."""
    if count is None:
        return ""
    if count < 1000:
        return f"{count} B"
    size = float(count)
    for unit in ("kB", "MB", "GB"):
        size /= 1000
        if size < 1000 or unit == "GB":
            break
    return f"{size:.1f} {unit}"
