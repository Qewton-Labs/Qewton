"""layouts: how the samples of each function with data are laid out.

Each function whose data is an array of samples, per instance of a batch or observed,
gets a `SampleLayout`, read by a `SampleReader` (see `model/readers.py`): one value, a
grid or points per sample, and whether its values sit at the points of a discrete
geometry, that of its DataConfiguration, of the set its data lies on, or of the set
the equations evaluate it on. Only the shapes and sizes of the data are read.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace

from qewton.config.variables import Variable
from qewton.equations.analysis.prepare.signatures import Signatures
from qewton.equations.diagnostics import Diagnostic, error, info, warning
from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import SetNode, coordinates_text
from qewton.equations.model import (
    UnreadableShape,
    BatchMatcher,
    BatchMismatch,
    Instances,
    PointLayout,
    SampleLayout,
    SampleReader,
    Role,
    Task,
)

# How messages show an empty set of batch axes.
NO_BATCH_AXES = "none"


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

    @property
    def count(self) -> int:
        """The number of samples: the instances the inputs and outputs pair up over
        if they do, else the fewest of any sampled function; 0 without any."""
        instances = self.instances
        if instances is not None:
            return len(instances)
        return min((layout.count for layout in self.inputs + self.outputs), default=0)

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
                f"{layout.name}: {coordinates_text(layout.batch or ()) or NO_BATCH_AXES}"
                for layout in self.outputs
            )
            return f"the outputs vary along different batch axes ({each})"
        (axes,) = along
        if not axes:
            return "the outputs do not vary per instance"
        apart = [layout for layout in self.inputs if not set(layout.batch) <= axes]  # type: ignore[arg-type]
        if apart:
            each = "; ".join(
                f"{layout.name}: {coordinates_text(layout.batch or ()) or NO_BATCH_AXES}"
                for layout in apart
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
    reader = SampleLayoutReader(task, table, inherited)
    layouts: dict[FunctionSymbol, SampleLayout] = {}
    diagnostics: list[Diagnostic] = []
    for function in sorted(task.data, key=lambda f: f.name):
        layout, found = reader.read(function)
        diagnostics += found
        if layout is not None:
            layouts[function] = layout
    return SampleLayouts(layouts, tuple(diagnostics))


class SampleLayoutReader:
    """Reads the layout of the samples of each function of `task` for the analysis,
    with what it notices about them: data that reads as nothing, one value per
    instance of a function with inputs, axes read in the order of the inputs, values
    that do not sit at the points of the geometry of their set, and batch axes that
    do not fit the task's.

    `table` gives the output shape of each function and the sets it is evaluated
    on, and `inherited` the batch axes each unknown depends on (None if not known).
    """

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

    def read(
        self, function: FunctionSymbol
    ) -> tuple[SampleLayout | None, tuple[Diagnostic, ...]]:
        """The layout of the samples of `function`, its batch axes matched, and what
        was noticed; None if its data is no array of instances or observations, or
        reads as nothing."""
        task = self.task
        data = task.data[function]
        if data.samples is None or not (
            task.per_instance(function) or function in task.observed
        ):
            return None, ()
        on = data.on if data.on is not None else _placing_set(self.table, function, task)
        try:
            reader = SampleReader.of(
                function,
                self.table[function].shape,
                on,
                task,
                data.config,
                task.batch_rule(function),
            )
            layout = reader.layout(data.samples)
        except UnreadableShape as problem:
            return None, (error(str(problem), function),)
        found = self._notes(layout)
        unplaced = self._unplaced(layout, on, given=data.on is not None)
        if unplaced is not None:
            found.append(unplaced)
        layout, mismatch = self._matched(function, layout)
        return layout, (*found, *mismatch)

    @staticmethod
    def _notes(layout: SampleLayout) -> list[Diagnostic]:
        """The notes on a layout: one value per instance of a function with inputs,
        and the axes of several coordinates read in the order of the inputs."""
        notes = []
        function = layout.function
        if not layout.field and function.coordinates() and layout.batch_shape:
            notes.append(
                info(
                    f"Each sample of {layout.name} is one value: it is constant in "
                    "each.",
                    function,
                )
            )
        if layout.field and layout.reading.assumes_input_order:
            order = ", ".join(str(c.name) for c in function.coordinates())
            notes.append(
                info(
                    f"The axes of the samples of {layout.name} are read in the order of "
                    f"its inputs ({order}), the output components last; describe them "
                    "with a DataConfiguration, FunctionData(..., config=...), if they "
                    "are stored in another order.",
                    function,
                )
            )
        return notes

    @staticmethod
    def _unplaced(
        layout: SampleLayout, on: SetNode | None, given: bool
    ) -> Diagnostic | None:
        """A note that the samples of `layout` do not sit at the points of the
        discrete geometry of the set `on` they lie on, along some coordinate; a
        warning if the data says it lies on the set (`given`). None if they do, or
        it has none."""
        unplaced = layout.reading.unplaced
        if not layout.field or not unplaced:
            return None
        shapes = ", ".join(f"{c.name}: {shape}" for c, shape in unplaced)
        report = warning if given else info
        return report(
            f"The samples of {layout.name} do not sit at the points of the geometry of "
            f"{on} along {coordinates_text(c for c, _ in unplaced)}, which have shape "
            f"({shapes}); "
            "their positions there are not known.",
            layout.function,
        )

    def _matched(
        self, function: FunctionSymbol, layout: SampleLayout
    ) -> tuple[SampleLayout, tuple[Diagnostic, ...]]:
        """`layout` with the batch axes of its data; unchanged, with an error, if
        they do not fit the task's."""
        depends = None if self.inherited is None else self.inherited.get(function, ())
        try:
            return replace(layout, batch=self.matcher.resolve(function, depends)), ()
        except BatchMismatch as problem:
            return layout, (error(str(problem), function),)


def _placing_set(
    table: Signatures, function: FunctionSymbol, task: Task
) -> SetNode | None:
    """The one full-dimensional set the function is evaluated on that has a discrete
    geometry; None if there is not exactly one."""
    found = [s for s in table[function].bulk if PointLayout.of(s, task) is not None]
    return found[0] if len(found) == 1 else None
