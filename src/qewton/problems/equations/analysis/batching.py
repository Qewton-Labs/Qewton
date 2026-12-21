"""`BatchingAnalysis`: the batch axes of a task, and what varies along each."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

from qewton.config.axes import BatchAxes
from qewton.problems.equations.analysis.dependencies import DependencyAnalysis
from qewton.problems.equations.analysis.kinds import KindAnalysis
from qewton.problems.equations.analysis.linearity import LinearityAnalysis, Split
from qewton.problems.equations.analysis.report import (
    Analysis,
    Report,
    function_text,
    numbers_text,
)
from qewton.problems.equations.data import Data
from qewton.problems.equations.expressions import FunctionSymbol, Linearity
from qewton.problems.equations.problem import Eq, Relation


class BatchMode(str, Enum):
    """How a given function enters the constraints.

    - SOURCE: only in terms without an unknown, such as a right-hand side, boundary
      or initial values.
    - OPERATOR_LINEAR: in terms with an unknown, linearly, such as nu in -nu·Δu.
    - OPERATOR_NONLINEAR: in terms with an unknown, nonlinearly, such as
      exp(nu)·Δu.
    - INEQUALITY: in an inequality or a complementarity, such as an obstacle.
    - UNUSED: in no constraint, such as a function other data is computed from.
    """

    SOURCE = "source"
    OPERATOR_LINEAR = "operator, linear"
    OPERATOR_NONLINEAR = "operator, nonlinear"
    INEQUALITY = "inequality"
    UNUSED = "in no constraint"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class Placement:
    """Where and how a given function enters the constraints.

    Args:
        mode: How it enters.
        constraints: The indices of the constraints it is in.

    Attributes:
        mode (BatchMode): How it enters; an inequality outranks the operator, the
            operator the source.
        constraints (tuple of int): The indices of the constraints it is in.
    """

    mode: BatchMode
    constraints: tuple[int, ...]

    @classmethod
    def of(
        cls,
        function: FunctionSymbol,
        splits: Sequence[Split],
        relations: Sequence[Relation],
    ) -> Placement:
        """The placement of a given function.

        Args:
            function: The function.
            splits: The split of each constraint.
            relations: The relation of each constraint in normal form.

        Returns:
            Placement: Where and how it enters.
        """
        found = tuple(
            i
            for i, split in enumerate(splits)
            if any(function in t.expr.symbols() for t in (*split.operator, *split.source))
        )
        operator = [
            t.expr
            for i in found
            for t in splits[i].operator
            if function in t.expr.symbols()
        ]
        if not found:
            mode = BatchMode.UNUSED
        elif any(relations[i] is not Eq for i in found):
            mode = BatchMode.INEQUALITY
        elif any(e.linearity((function,)) is Linearity.NONLINEAR for e in operator):
            mode = BatchMode.OPERATOR_NONLINEAR
        elif operator:
            mode = BatchMode.OPERATOR_LINEAR
        else:
            mode = BatchMode.SOURCE
        return cls(mode, found)

    def __str__(self) -> str:
        """The mode with the numbers of the constraints, e.g. "source in 1, 3"."""
        if not self.constraints:
            return str(self.mode)
        return f"{self.mode} in {numbers_text(self.constraints)}"


class BatchingAnalysis(Analysis):
    """The batch axes of the task, the functions that vary along each, and the
    check that observations and references vary as their unknowns do.

    A given function varies along the batch axes of its data (`Task.batch_axes_of`).
    An unknown varies along those of the given functions it depends on (see
    `DependencyAnalysis`); an open unknown also along those of its own observations
    and references, so an unknown coefficient is found once per instance if its own
    data varies, and is shared by all instances otherwise. The observations and the
    reference of an unknown vary along exactly its batch axes, one value per
    instance; with given data to come, they may vary along more.

    Attributes:
        batch_axes (tuple of BatchAxes): The batch axes of the data, in order of
            first use.
        varying (dict): Each function that varies with its batch axes, in that
            order.
        varies_with (dict): Each varying unknown with the functions whose own
            data makes it vary: the given functions it depends on, and the open
            unknowns among it and those it depends on.
        placements (dict): Each varying given function with its `Placement`.

    Raises:
        ValueError: For observations or a reference that do not vary along
            exactly the batch axes of their unknown.
    """

    title = "batching"
    checks = True

    def __init__(self, report: Report):
        super().__init__(report)
        task = self.task
        dependencies = report[DependencyAnalysis]
        self.batch_axes = task.instances.batch_axes
        given = {f: self._axes(data) for f, data in task.given.items()}
        own = {u: self._axes(*self._data_of(u)) for u in dependencies.open}
        seeds = {**given, **own}
        varying = {f: axes for f, axes in given.items() if axes}
        self.varies_with = {}
        for unknown in task.unknowns:
            reached = (*dependencies.depends_on[unknown], unknown)
            axes = self._ordered(a for f in reached for a in seeds.get(f, ()))
            if axes:
                varying[unknown] = axes
                self.varies_with[unknown] = tuple(f for f in reached if seeds.get(f))
        self.varying = varying
        splits = report[LinearityAnalysis].splits
        relations = report[KindAnalysis].relations
        self.placements = {
            f: Placement.of(f, splits, relations) for f in varying if f in task.given
        }
        self._own = own
        self._check()

    def _axes(self, *data: Data | None) -> tuple[BatchAxes, ...]:
        # The batch axes some of the data varies along.
        found = (a for d in data if d is not None for a in self.task.batch_axes_of(d))
        return self._ordered(found)

    def _ordered(self, axes: Iterable[BatchAxes]) -> tuple[BatchAxes, ...]:
        # The batch axes, in the order of the task.
        found = set(axes)
        return tuple(a for a in self.batch_axes if a in found)

    def _data_of(self, unknown: FunctionSymbol) -> tuple[Data | None, ...]:
        # The observations and the reference of an unknown.
        return (self.task.observed.get(unknown), self.task.reference.get(unknown))

    def along(self, batch: BatchAxes) -> tuple[FunctionSymbol, ...]:
        """The functions that vary along a batch axes.

        Args:
            batch: A batch axes of the task.

        Returns:
            tuple of FunctionSymbol: The functions, given ones first.
        """
        return tuple(f for f, axes in self.varying.items() if batch in axes)

    # region check

    def _check(self) -> None:
        # The observations and references of each unknown vary along its batch axes.
        roles = (
            ("observations", "do", "vary", self.task.observed),
            ("reference", "does", "varies", self.task.reference),
        )
        for label, do, vary, entries in roles:
            for unknown, data in entries.items():
                found = set(self._axes(data))
                expected = set(self.varying.get(unknown, ()))
                missing = self._axes_text(expected - found, data)
                extra = (
                    ""
                    if self._may_vary(unknown)
                    else self._axes_text(found - expected, data)
                )
                if missing and extra:
                    raise ValueError(
                        f"The {label} of {unknown} {vary} along {extra} instead of "
                        f"{missing}, which {unknown} varies along. Data of the same "
                        f"instances shares one BatchAxes object: give the {label} of "
                        f"{unknown} the same BatchAxes objects as that data."
                    )
                if missing:
                    raise ValueError(
                        f"{unknown} varies along {missing}, but its {label} {do} not. "
                        f"Give the {label} of {unknown} these batch axes too, the same "
                        "BatchAxes objects, with one value per instance."
                    )
                if extra:
                    raise ValueError(
                        f"The {label} of {unknown} {vary} along {extra}, but {unknown} "
                        f"does not: {self._varies_text(unknown, data)}. Data of the same "
                        "instances shares one BatchAxes object."
                    )

    def _may_vary(self, unknown: FunctionSymbol) -> bool:
        # Whether an unknown depends on given data that comes later.
        depends_on = self.report[DependencyAnalysis].depends_on[unknown]
        return any(f in self.task.missing for f in depends_on)

    def _varies_text(self, unknown: FunctionSymbol, checked: Data) -> str:
        # What an unknown varies along, and why, for the error about `checked`.
        if unknown in self.varying:
            axes = self._axes_text(self.varying[unknown], checked)
            return f"{unknown} varies only along {axes}"
        depends_on = self.report[DependencyAnalysis].depends_on[unknown]
        sources = [str(f) for f in depends_on if f in self.task.given]
        if not sources:
            return f"{unknown} depends on no given function"
        names = ", ".join(sources)
        return f"{unknown} depends on {names}, whose data has no batch axes"

    def _axes_text(self, axes: Iterable[BatchAxes], checked: Data | None = None) -> str:
        # Batch axes by the data that has them, besides `checked`, e.g. "the batch
        # axes of the data of f (5 instances)".
        texts = []
        for batch in self._ordered(axes):
            owners = self._owners_text(batch, checked)
            name = (
                f"the batch axes of {owners}"
                if owners
                else "batch axes no other data has"
            )
            texts.append(f"{name} ({self._count_text(batch)})")
        return "; ".join(texts)

    def _owners_text(self, batch: BatchAxes, checked: Data | None) -> str:
        # The data besides `checked` that varies along a batch axes, e.g. "the data
        # of f, nu".
        roles = (
            ("the data", self.task.given),
            ("the observations", self.task.observed),
            ("the reference", self.task.reference),
        )
        found = []
        for label, entries in roles:
            names = [
                str(f)
                for f, d in entries.items()
                if d is not checked and batch in self._axes(d)
            ]
            if names:
                found.append(f"{label} of {', '.join(names)}")
        return " and ".join(found)

    def _count_text(self, batch: BatchAxes) -> str:
        # The number of instances of a batch axes.
        count = self.task.instances.count(batch)
        return "instances open" if count is None else f"{count} instances"

    # endregion

    def __str__(self) -> str:
        if not self.batch_axes:
            return "no batch axes"
        lines = []
        for number, batch in enumerate(self.batch_axes, start=1):
            lines.append(f"batch {number}: {self._count_text(batch)}")
            functions = self.along(batch)
            for function in functions:
                if function in self.placements:
                    lines.append(
                        f"  {function_text(function)}: {self.placements[function]}"
                    )
                elif batch in self._own.get(function, ()):
                    lines.append(f"  {function}: {self._roles_text(function, batch)}")
            unknowns = [str(f) for f in functions if f in self.task.unknowns]
            lines.append(f"  reaches {', '.join(unknowns) or 'no unknown'}")
        return "\n".join(lines)

    def _roles_text(self, unknown: FunctionSymbol, batch: BatchAxes) -> str:
        # The data of an open unknown that varies along a batch axes.
        roles = zip(("observed", "reference"), self._data_of(unknown))
        return ", ".join(label for label, d in roles if batch in self._axes(d))
