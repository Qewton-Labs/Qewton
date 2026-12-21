"""`TaskKindAnalysis`: what the task asks for, as its `Direction` and its
`BatchKind`."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

from qewton.problems.equations.analysis.batching import BatchingAnalysis
from qewton.problems.equations.analysis.dependencies import DependencyAnalysis
from qewton.problems.equations.analysis.determination import (
    DeterminationAnalysis,
    Determined,
)
from qewton.problems.equations.analysis.report import Analysis, Report, function_text
from qewton.problems.equations.expressions import FunctionSymbol


class Direction(str, Enum):
    """Which way the task runs, from how it determines its unknowns (see
    `Determined`).

    - FORWARD: the equations determine every unknown; observations, if any, come
      on top.
    - INVERSE: some unknowns are determined only with observations.
    - DATA_DRIVEN: no equation determines an unknown; observations do.
    - UNDERDETERMINED: some unknown is not determined at all.
    """

    FORWARD = "forward"
    INVERSE = "inverse"
    DATA_DRIVEN = "data driven"
    UNDERDETERMINED = "underdetermined"

    def __str__(self) -> str:
        return self.value


class BatchKind(str, Enum):
    """What varies from one instance of the task to the next (see
    `BatchingAnalysis`).

    - SINGLE: no input of the unknowns varies: one problem, solved once or for
      each instance of its observations.
    - PARAMETER_STUDY: the unknowns vary with constants only, such as a
      coefficient drawn per instance.
    - OPERATOR_LEARNING: the unknowns vary with a function of coordinates, such as
      a source or initial values.
    """

    SINGLE = "single"
    PARAMETER_STUDY = "parameter study"
    OPERATOR_LEARNING = "operator learning"

    def __str__(self) -> str:
        return self.value


class TaskKindAnalysis(Analysis):
    """The kind of the task: its `Direction` and its `BatchKind`, each with the
    reason.

    The inputs of a varying unknown are the functions it varies with (see
    `BatchingAnalysis.varies_with`) other than itself.

    Attributes:
        direction (Direction): Which way the task runs.
        direction_reason (str): Why, e.g. "nu is determined only with
            observations".
        batch_kind (BatchKind): What varies from one instance to the next.
        batch_reason (str): Why, e.g. "u varies with f(x, t)".
    """

    title = "task kind"

    def __init__(self, report: Report):
        super().__init__(report)
        self.direction, self.direction_reason = self._direction()
        self.batch_kind, self.batch_reason = self._batch_kind()

    def _direction(self) -> tuple[Direction, str]:
        # The direction, the first that applies in the order of `Direction`
        # reversed: underdetermined, data driven, inverse, forward.
        determination = self.report[DeterminationAnalysis]
        missing = determination.of_kind(Determined.NOT)
        if missing:
            return (
                Direction.UNDERDETERMINED,
                f"{_clause(missing, 'is', 'are')} not determined",
            )
        determined_by = self.report[DependencyAnalysis].determined_by
        if self.task.unknowns and not any(determined_by.values()):
            return Direction.DATA_DRIVEN, "no equation determines an unknown"
        found = determination.of_kind(Determined.OBSERVATIONS)
        if found:
            reason = f"{_clause(found, 'is', 'are')} determined only with observations"
            return Direction.INVERSE, reason
        return Direction.FORWARD, "the equations determine every unknown"

    def _batch_kind(self) -> tuple[BatchKind, str]:
        # The batch kind, from the inputs of the varying unknowns.
        varies_with = self.report[BatchingAnalysis].varies_with
        varying = [u for u in self.task.unknowns if u in varies_with]
        inputs = tuple(
            dict.fromkeys(f for u in varying for f in varies_with[u] if f is not u)
        )
        if not inputs:
            return BatchKind.SINGLE, "no input of the unknowns varies"
        reason = f"{_clause(varying, 'varies', 'vary')} with "
        reason += ", ".join(function_text(f) for f in inputs)
        if any(f.free_coordinates for f in inputs):
            return BatchKind.OPERATOR_LEARNING, reason
        return BatchKind.PARAMETER_STUDY, reason

    def __str__(self) -> str:
        return "\n".join(
            [
                f"{self.direction}: {self.direction_reason}",
                f"{self.batch_kind}: {self.batch_reason}",
            ]
        )


def _clause(functions: Sequence[FunctionSymbol], singular: str, plural: str) -> str:
    # The functions with a verb that agrees, e.g. "nu is" or "nu, f are".
    names = ", ".join(str(f) for f in functions)
    return f"{names} {singular if len(functions) == 1 else plural}"
