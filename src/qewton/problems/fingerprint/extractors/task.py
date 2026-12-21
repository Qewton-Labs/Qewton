"""`TaskFeatures`: what the task asks, from its roles and `TaskKindAnalysis`."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from qewton.problems.equations import (
    BatchingAnalysis,
    BatchKind,
    Direction,
    FunctionSymbol,
    Task,
    TaskKindAnalysis,
)
from qewton.problems.fingerprint.features import (
    Extractor,
    Feature,
    FeatureKind,
    FeatureName,
)


class TaskFeature(FeatureName):
    """What the task asks (`TaskFeatures`); every task has these."""

    DIRECTION = (
        "task.direction",
        FeatureKind.CATEGORY,
        "Which way the task runs: forward (the equations determine every unknown), "
        "inverse (an unknown is determined only with observations), data driven (no "
        "equation determines an unknown) or underdetermined.",
        Direction,
    )
    BATCH_KIND = (
        "task.batch_kind",
        FeatureKind.CATEGORY,
        "What varies from one instance to the next: nothing (single), constants "
        "(parameter study) or functions of coordinates (operator learning).",
        BatchKind,
    )
    EQUATIONS = (
        "task.equations",
        FeatureKind.BOOL,
        "Whether the problem has constraints; false when learning from data alone.",
    )
    TIME_DEPENDENT = (
        "task.time_dependent",
        FeatureKind.BOOL,
        "Whether the problem has a time coordinate.",
    )
    UNKNOWNS = "task.unknowns", FeatureKind.INT, "The number of unknowns."
    VARYING = (
        "task.varying",
        FeatureKind.INT,
        "The number of given functions whose data varies from one instance to the "
        "next.",
    )
    OBSERVED = (
        "task.observed",
        FeatureKind.INT,
        "The number of unknowns with observations.",
    )
    NOISY = (
        "task.noisy",
        FeatureKind.BOOL,
        "Whether the data of a given function or the observations of an unknown are "
        "marked noisy.",
    )


class TaskFeatures(Extractor):
    """The direction and batch kind of the task, and its roles."""

    produces = tuple(TaskFeature)

    def extract(self, task: Task) -> Iterator[Feature]:
        kind = task.report[TaskKindAnalysis]
        yield TaskFeature.DIRECTION.feature(kind.direction, kind.direction_reason)
        yield TaskFeature.BATCH_KIND.feature(kind.batch_kind, kind.batch_reason)
        problem = task.problem
        count = len(problem.constraints)
        yield TaskFeature.EQUATIONS.feature(bool(count), f"{count} constraints")
        time = problem.time
        yield TaskFeature.TIME_DEPENDENT.feature(
            time is not None, f"time is {time.name}" if time else "no time coordinate"
        )
        yield TaskFeature.UNKNOWNS.feature(len(task.unknowns), names(task.unknowns))
        varying = [f for f in task.report[BatchingAnalysis].varying if f in task.given]
        yield TaskFeature.VARYING.feature(len(varying), names(varying))
        yield TaskFeature.OBSERVED.feature(len(task.observed), names(task.observed))
        data = {**task.given, **task.observed}
        noisy = [f for f, d in data.items() if d is not None and d.noisy]
        yield TaskFeature.NOISY.feature(bool(noisy), names(noisy) or "no noisy data")


def names(functions: Iterable[FunctionSymbol]) -> str:
    """The names of functions, as reasons list them.

    Args:
        functions: The functions.

    Returns:
        str: Their names in order, comma-separated.
    """
    return ", ".join(str(f) for f in functions)
