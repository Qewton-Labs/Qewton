"""layouts: how the samples of each function with data are laid out.

Each function whose data is an array of samples, per instance of a batch or observed,
gets a `SampleLayout`, read by `ShapeReader` (see `model/layout.py`): one value, a grid or
points per sample, and whether its values sit at the points of a discrete geometry,
that of its DataConfiguration, of the set its data lies on, or of the set the
equations evaluate it on. Only the shapes and sizes of the data are read.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace

from qewton.config.variables import Variable
from qewton.equations.analysis.prepare.signatures import Signatures
from qewton.equations.diagnostics import Diagnostic, error, info, warning
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.geometry.sets import SetNode
from qewton.equations.model.axes import UnreadableShape
from qewton.equations.model.batches import BatchMatcher, BatchMismatch, Instances
from qewton.equations.model.layout import PointLayout, SampleLayout, ShapeReader
from qewton.equations.model.task import Role, Task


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

    def sides(self, task: Task) -> SampleSides:
        """The layouts of the sampled inputs, the varying functions, and of the
        sampled outputs, the unknowns: for a learned mapping its inputs and outputs
        in its order, else in order of name."""
        order = task.mapping.functions if task.mapping is not None else tuple(self.table)
        sampled = [f for f in order if f in self.table]
        return SampleSides(
            tuple(self.table[f] for f in sampled if task.roles[f] is Role.VARYING),
            tuple(self.table[f] for f in sampled if task.roles[f] is Role.UNKNOWN),
        )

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


@dataclass(frozen=True)
class SampleSides:
    """The sampled inputs of a task (its varying functions) and outputs (its unknowns
    with samples), and how their samples pair up.

    They pair up if both sides are sampled, the batch axes of each are known, every
    output varies along the same batch axes and every input along some of them.
    An instance is then one index per batch axis the outputs vary along
    (`instances`): each output has one sample per instance, and each input the
    sample at its part of the index, as a_i and f_j with u_ij.
    """

    inputs: tuple[SampleLayout, ...]
    outputs: tuple[SampleLayout, ...]

    @property
    def unpaired(self) -> str | None:
        """Why the samples of the inputs and outputs do not pair up; None if they
        do."""
        return self._unknown() or self._apart()

    @property
    def instances(self) -> Instances | None:
        """Every instance the inputs and outputs pair up over, along the batch axes
        of the outputs in order of name; None if they do not pair up."""
        if self.unpaired is not None:
            return None
        lengths: dict[Variable, int] = {}
        for layout in self.outputs:
            lengths.update(zip(layout.batch, layout.batch_shape))  # type: ignore[arg-type]
        axes = tuple(sorted(lengths, key=lambda axis: str(axis.name)))
        return Instances(axes, tuple(lengths[axis] for axis in axes))

    def _unknown(self) -> str | None:
        """Why the batch axes of the two sides cannot be compared: a side without
        samples or data whose batch axes are not known."""
        if not self.inputs:
            return "the task has no sampled inputs"
        if not self.outputs:
            return "the task has no sampled outputs"
        untold = [
            layout.name for layout in self.inputs + self.outputs if layout.batch is None
        ]
        if untold:
            return f"the batch axes of {', '.join(untold)} are not known"
        return None

    def _apart(self) -> str | None:
        """Why the known batch axes of the two sides do not pair up."""
        along = {frozenset(layout.batch) for layout in self.outputs}  # type: ignore[arg-type]
        if len(along) > 1:
            each = "; ".join(
                f"{layout.name}: {_axes_text(layout.batch)}" for layout in self.outputs
            )
            return f"the outputs vary along different batch axes ({each})"
        (axes,) = along
        if not axes:
            return "the outputs do not vary per instance"
        apart = [layout for layout in self.inputs if not set(layout.batch) <= axes]  # type: ignore[arg-type]
        if apart:
            each = "; ".join(
                f"{layout.name}: {_axes_text(layout.batch)}" for layout in apart
            )
            return f"some inputs vary along batch axes the outputs do not ({each})"
        return None


def build_sample_layouts(
    task: Task,
    table: Signatures,
    inherited: Mapping[FunctionSymbol, tuple[Variable, ...]] | None = None,
) -> SampleLayouts:
    """The layout of the samples of every function whose data is an array of
    instances or of observations (fixed values are checked when they are given).

    `table` gives the output shape of each function and the sets it is evaluated on,
    and `inherited` the batch axes each unknown depends on (see
    `structure/batch_axes.py`); without it they are not known. A function whose
    samples read as nothing is left out, with an error; tasks check their data when
    it is given, so this only happens for data that changed shape. The batch axes of
    each layout are matched with the task's (`BatchMatcher`); an error says where
    that fails, and the layout's `batch` stays None.
    """
    builder = _LayoutBuilder(task, table, inherited)
    layouts: dict[FunctionSymbol, SampleLayout] = {}
    for function in sorted(task.data, key=lambda f: f.name):
        layout = builder.layout(function)
        if layout is not None:
            layouts[function] = layout
    return SampleLayouts(layouts, tuple(builder.diagnostics))


class _LayoutBuilder:
    """Reads the layout of the samples of one function of `task` after another,
    collecting what it notices in `diagnostics`."""

    def __init__(
        self,
        task: Task,
        table: Signatures,
        inherited: Mapping[FunctionSymbol, tuple[Variable, ...]] | None,
    ) -> None:
        self.task = task
        self.table = table
        self.inherited = inherited
        self.matcher = BatchMatcher(task)
        self.diagnostics: list[Diagnostic] = []

    def layout(self, function: FunctionSymbol) -> SampleLayout | None:
        """The layout of the samples of `function`, its batch axes matched; None if
        its data is no array of instances or observations, or reads as nothing."""
        task = self.task
        data = task.data[function]
        if data.samples is None or not (
            task.per_instance(function) or function in task.observed
        ):
            return None
        on = data.on if data.on is not None else _placing_set(self.table, function, task)
        try:
            reader = ShapeReader.of(
                function,
                self.table[function].shape,
                on,
                task.meshes,
                data.config,
                task.batch_rule(function),
            )
        except UnreadableShape as problem:
            self.diagnostics.append(error(str(problem), function))
            return None
        layout, found = reader.layout(data.samples, on)
        self.diagnostics += found
        if layout is None:
            return None
        outside = reader.outside(layout, on)
        if outside is not None:
            report = warning if data.on is not None else info
            self.diagnostics.append(report(outside, function))
        return self._matched(function, layout)

    def _matched(self, function: FunctionSymbol, layout: SampleLayout) -> SampleLayout:
        """`layout` with the batch axes of its data; unchanged, with an error, if
        they do not fit the task's."""
        depends = None if self.inherited is None else self.inherited.get(function, ())
        try:
            return replace(layout, batch=self.matcher.resolve(function, depends))
        except BatchMismatch as problem:
            self.diagnostics.append(error(str(problem), function))
            return layout


def _placing_set(
    table: Signatures, function: FunctionSymbol, task: Task
) -> SetNode | None:
    """The one full-dimensional set the function is evaluated on that has a discrete
    geometry; None if there is not exactly one."""
    found = [
        s for s in table[function].bulk if PointLayout.of(s, task.meshes) is not None
    ]
    return found[0] if len(found) == 1 else None


def _axes_text(axes: Iterable[Variable] | None) -> str:
    """Batch axes as text, "none" for none."""
    return ", ".join(str(axis.name) for axis in axes or ()) or "none"
