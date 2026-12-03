"""layouts: how the samples of each function with data are laid out.

Each function whose data is an array of samples, per instance of a batch or observed,
gets a `SampleLayout`, read by `ShapeReader` (see `model/layout.py`): one value, a grid or
points per sample, and whether its values sit at the points of a discrete geometry,
that of the set its data lies on or of the set the equations evaluate it on. Only the
shapes and sizes of the data are read.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from qewton.equations.analysis.prepare.signatures import Signatures
from qewton.equations.diagnostics import Diagnostic, info, warning
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.geometry.sets import SetNode
from qewton.equations.model.layout import PointLayout, SampleLayout, ShapeReader
from qewton.equations.model.task import LearnedMapping, Task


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


def build_sample_layouts(task: Task, table: Signatures) -> SampleLayouts:
    """The layout of the samples of every function whose data is an array of
    instances or of observations (fixed values are checked when they are given).

    `table` gives the output shape of each function and the sets it is evaluated on.
    A function whose samples read as nothing is left out, with an error; tasks check
    their data when it is given, so this only happens for data that changed shape.
    """
    layouts: dict[FunctionSymbol, SampleLayout] = {}
    diagnostics: list[Diagnostic] = []
    for function, data in sorted(task.data.items(), key=lambda item: item[0].name):
        samples = data.samples
        if samples is None or not (
            task.per_instance(function) or function in task.observed
        ):
            continue
        if data.on is not None:
            on, points = data.on, PointLayout.of(data.on, task.meshes)
        else:
            on, points = _placing_set(table, function, task)
        reader = ShapeReader(function, table[function].shape, points)
        layout, found = reader.layout(
            samples, on, per_instance=task.per_instance(function)
        )
        diagnostics += found
        if layout is None:
            continue
        if points is not None and layout.field and not layout.placed:
            report = warning if data.on is not None else info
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
        if (points := PointLayout.of(s, task.meshes)) is not None
    ]
    return found[0] if len(found) == 1 else (None, None)
