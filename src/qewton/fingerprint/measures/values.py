"""The samples a data analysis draws, as tensors of one computing backend.

`SampledValues.draw` draws up to a given number of samples of every sampled
function of a task (see `SampleLayouts`). The inputs are the varying functions and
the outputs the unknowns with data. When they pair up, it draws instances, an index
per batch axis the outputs vary along (`Instances`), and each function the samples
of those instances; `Pairing` says which drawn input samples belong to each drawn
output sample. An input of a product of batch axes pairs with every output sample
at its index, as a_i with u_ij. Otherwise each function draws its own samples.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from math import prod
from typing import Any, ClassVar

import numpy as np

from qewton.backends import ComputingBackend, NumPyBackend
from qewton.config.variables import Variable
from qewton.equations.analysis.context import AnalysisContext
from qewton.equations.analysis.layouts import SampleSides
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.model.axes import CoordinateAxes
from qewton.equations.model.layout import Discretization, SampleLayout
from qewton.fingerprint.measures.compute import Calculator

Entry = tuple[int, ...]


class Side(Enum):
    """The side of a task a sampled function is on: an input (a varying function)
    or an output (an unknown with data)."""

    INPUTS = "inputs"
    OUTPUTS = "outputs"


@dataclass(frozen=True, eq=False)
class SampledFunction:
    """The drawn samples of one function.

    `entries` holds the drawn samples, each an index per batch axis of the data in
    stored order (() for a single value). `tensors` holds one tensor per drawn
    sample, of shape (*points, components): the point axes of its layout, in the
    order of the function's inputs (a sample stored in another order, as its
    DataConfiguration says, is rearranged), then one axis of its output components
    (1 for a scalar). `stacked` holds them along a first axis, (samples, *points,
    components), or is None if the drawn samples differ in their points.
    """

    # The longest side of the points of a coordinate, as `positions` scales them.
    EXTENT: ClassVar[float] = 1.0

    layout: SampleLayout
    side: Side
    entries: tuple[Entry, ...]
    tensors: tuple[Any, ...]
    stacked: Any
    backend: type[ComputingBackend]

    @classmethod
    def draw(
        cls,
        layout: SampleLayout,
        side: Side,
        entries: tuple[Entry, ...],
        backend: type[ComputingBackend],
    ) -> SampledFunction:
        """The samples of `layout`'s function at `entries`."""
        body = next(iter(layout.sizes)) if len(layout.sizes) == 1 else None
        tensors = tuple(
            cls._shaped(layout.tensor(entry, backend), body, layout.components, backend)
            for entry in entries
        )
        same = len({tuple(t.shape) for t in tensors}) == 1
        stacked = backend.math.stack(list(tensors)) if same else None
        return cls(layout, side, entries, tensors, stacked, backend)

    @staticmethod
    def _shaped(
        tensor: Any,
        body: tuple[int, ...] | None,
        components: int,
        backend: type[ComputingBackend],
    ) -> Any:
        """One sample with shape (*body, components), or (points, components) if
        its size does not fit `body`. One value per point of a function with several
        components fills every component."""
        math = backend.math
        size = prod(tensor.shape)
        if body is not None and prod(body) * components == size:
            return math.reshape(tensor, (*body, components))
        if body is not None and prod(body) == size:
            column = math.reshape(tensor, (*body, 1))
            return math.concatenate([column] * components, axis=-1)
        if size % components == 0:
            return math.reshape(tensor, (size // components, components))
        column = math.reshape(tensor, (size, 1))
        return math.concatenate([column] * components, axis=-1)

    @property
    def name(self) -> str:
        return self.layout.name

    @property
    def count(self) -> int:
        """The number of drawn samples."""
        return len(self.entries)

    @property
    def field(self) -> bool:
        """Whether a sample holds values at several points (see `SampleLayout`)."""
        return self.layout.field

    @property
    def grid(self) -> bool:
        """Whether the samples are on one grid: grid axes, the same in each."""
        return (
            self.layout.discretization is Discretization.GRID and self.stacked is not None
        )

    @property
    def grid_axes(self) -> tuple[int, ...]:
        """The axes of `stacked` along the grid: all but the first and the last."""
        return tuple(range(1, len(self.stacked.shape) - 1)) if self.grid else ()

    @property
    def components(self) -> int:
        return self.layout.components

    @cached_property
    def finite(self) -> bool:
        """Whether every drawn value is finite."""
        math = self.backend.math
        return all(
            bool(self.backend.to_numpy(math.all(math.isfinite(t)))) for t in self.tensors
        )

    @cached_property
    def coordinates(self) -> tuple[np.ndarray, ...] | None:
        """For each coordinate of a sample, its points, one row each in the order of
        the values, scaled so that their longest side spans `EXTENT`; a grid without
        a geometry stands at its array indices. None if the positions are not known
        or the samples differ in their points."""
        blocks = self.layout.coordinate_axes()
        if blocks is None or self.stacked is None:
            return None
        found = tuple(self._scaled(block) for block in blocks)
        if any(points is None for points in found):
            return None
        return found  # type: ignore[return-value]

    @property
    def placed(self) -> bool:
        """Whether the positions of the points are known (see `coordinates`)."""
        return self.coordinates is not None

    def positions(self, points: np.ndarray) -> np.ndarray | None:
        """The positions of the points `points` of a sample, indices into its values
        row-major over `stacked.shape[1:-1]`, one row each: the scaled components of
        every coordinate (see `coordinates`). None if they are not known."""
        coordinates = self.coordinates
        if coordinates is None:
            return None
        indices = np.unravel_index(np.asarray(points), [len(c) for c in coordinates])
        return np.concatenate([c[i] for c, i in zip(coordinates, indices)], axis=1)

    @classmethod
    def _scaled(cls, axes: CoordinateAxes) -> np.ndarray | None:
        """The points along one coordinate, one row each in the order of its values,
        scaled so that their longest side spans `EXTENT`; None if not known."""
        if axes.geometry is not None:
            points = np.asarray(axes.geometry.coordinates(), dtype=float)
        elif axes.discretization is Discretization.GRID:
            grids = np.meshgrid(
                *(np.arange(n, dtype=float) for n in axes.shape), indexing="ij"
            )
            points = np.stack([grid.ravel() for grid in grids], axis=1)
        else:
            return None
        if len(points) != prod(axes.shape):  # type: ignore[arg-type]
            return None
        low = points.min(axis=0)
        span = float((points.max(axis=0) - low).max())
        return (points - low) * (cls.EXTENT / span) if span > 0 else points - low

    @cached_property
    def flat(self) -> Any:
        """Every drawn value, one row per point of every sample: (points,
        components)."""
        math = self.backend.math
        rows = [math.reshape(t, (-1, self.components)) for t in self.tensors]
        return math.concatenate(rows, axis=0)


@dataclass(frozen=True)
class Pairing:
    """How the drawn samples of the inputs and outputs of a task pair up.

    `instances` holds the drawn instances, an index per batch axis in `axes`, those
    the outputs vary along. `rows` holds, for each function, the position among its
    drawn samples of its sample at each instance: an output has one per instance,
    an input one per index along its own axis, shared by the instances there.
    """

    axes: tuple[Variable, ...]
    instances: tuple[Entry, ...]
    rows: Mapping[FunctionSymbol, tuple[int, ...]]

    @property
    def count(self) -> int:
        """The number of drawn instances."""
        return len(self.instances)

    def rows_of(self, function: SampledFunction) -> tuple[int, ...]:
        """The position of the drawn sample of `function` at each instance."""
        return self.rows[function.layout.function]

    @classmethod
    def draw(
        cls, sides: SampleSides, count: int, seed: int
    ) -> tuple[Pairing, dict[FunctionSymbol, tuple[Entry, ...]]]:
        """Up to `count` of the instances the inputs and outputs of `sides` pair up
        over, and the entries each function draws for them. Raises ValueError if
        they do not pair up."""
        instances = sides.instances
        if instances is None:
            raise ValueError(f"The samples do not pair up: {sides.unpaired}.")
        drawn = instances.draw(count, seed)
        entries: dict[FunctionSymbol, tuple[Entry, ...]] = {}
        rows: dict[FunctionSymbol, tuple[int, ...]] = {}
        for layout in sides.inputs + sides.outputs:
            at = [instances.project(index, layout.batch) for index in drawn]  # type: ignore[arg-type]
            own = tuple(sorted(set(at)))
            position = {entry: i for i, entry in enumerate(own)}
            entries[layout.function] = own
            rows[layout.function] = tuple(position[entry] for entry in at)
        return cls(instances.axes, drawn, rows), entries


@dataclass(frozen=True, eq=False)
class SampledValues:
    """The samples a data analysis drew from a task, one `SampledFunction` per
    sampled function, as tensors of `backend`.

    `pairing` says how the drawn samples of inputs and outputs pair up, None if they
    do not; then `unpaired` says why.
    """

    functions: tuple[SampledFunction, ...]
    backend: type[ComputingBackend]
    seed: int
    unpaired: str | None
    pairing: Pairing | None = None

    @classmethod
    def draw(
        cls,
        ctx: AnalysisContext,
        count: int,
        seed: int = 0,
        backend: type[ComputingBackend] | None = None,
    ) -> SampledValues:
        """Up to `count` samples of every sampled function of the task of `ctx`, as
        tensors of `backend`: by default the backend of the data, numpy if the
        functions use different ones. Paired inputs and outputs draw up to `count`
        instances, each function the samples of those."""
        sides = ctx.sample_layouts.sides(ctx.task)
        chosen = backend or cls._common_backend(sides.inputs + sides.outputs)
        unpaired = sides.unpaired
        pairing, entries = (
            Pairing.draw(sides, count, seed) if unpaired is None else (None, {})
        )
        functions = tuple(
            SampledFunction.draw(
                layout,
                side,
                entries.get(layout.function) or layout.instances.draw(count, seed),
                chosen,
            )
            for side, layouts in (
                (Side.INPUTS, sides.inputs),
                (Side.OUTPUTS, sides.outputs),
            )
            for layout in layouts
        )
        return cls(functions, chosen, seed, unpaired, pairing)

    @staticmethod
    def _common_backend(layouts: Iterable[SampleLayout]) -> type[ComputingBackend]:
        found = {layout.samples.backend for layout in layouts}
        return found.pop() if len(found) == 1 else NumPyBackend

    @cached_property
    def calc(self) -> Calculator:
        """The calculator of `backend`."""
        return Calculator(self.backend)

    @property
    def count(self) -> int:
        """The number of samples the measures use: the drawn instances if inputs and
        outputs pair up, else the fewest samples drawn of any function; 0 without
        functions."""
        if self.pairing is not None:
            return self.pairing.count
        return min((f.count for f in self.functions), default=0)

    def side(self, side: Side) -> tuple[SampledFunction, ...]:
        """The sampled functions on `side`."""
        return tuple(f for f in self.functions if f.side is side)

    def select(
        self,
        side: Side | None = None,
        *,
        fields: bool = False,
        stacked: bool = False,
        grid: bool = False,
        placed: bool = False,
        least: int = 1,
    ) -> tuple[SampledFunction, ...]:
        """The sampled functions with finite values and at least `least` drawn
        samples, on `side` (both if None); only fields, only those with the same
        points in every sample (`stacked`), only those on a grid, or only those
        whose positions are known (`placed`), if asked."""
        chosen: Iterable[SampledFunction] = (
            self.functions if side is None else self.side(side)
        )
        return tuple(
            f
            for f in chosen
            if f.finite
            and f.count >= least
            and (f.field or not fields)
            and (f.stacked is not None or not stacked)
            and (f.grid or not grid)
            and (f.placed or not placed)
        )
