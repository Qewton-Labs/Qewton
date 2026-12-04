"""recommend: assess every approach for a task and rank them.

    recommendation = recommend(task)       # a Task, an AnalysisContext or a Fingerprint
    print(recommendation)                  # every approach with its fit and reasons
    recommendation.best                    # the suitable approaches, best first

Approaches rank by their `Fit`, then by the number of preferences that hold.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from qewton.equations.analysis.context import AnalysisContext
from qewton.equations.model.task import Task
from qewton.fingerprint.approaches.approach import Approach, Assessment, Fit
from qewton.fingerprint.features.fingerprint import Fingerprint


@dataclass(frozen=True)
class Recommendation:
    """The assessment of every approach for one fingerprint, best first."""

    fingerprint: Fingerprint
    assessments: tuple[Assessment, ...]

    @property
    def best(self) -> tuple[Assessment, ...]:
        """The assessments of the approaches that apply, best first."""
        return tuple(a for a in self.assessments if a.fit is not Fit.UNSUITABLE)

    def of(self, approach: type[Approach]) -> Assessment:
        """The assessment of `approach`; a KeyError if it was not assessed."""
        for assessment in self.assessments:
            if assessment.approach is approach:
                return assessment
        raise KeyError(f"{approach.__name__} was not assessed.")

    def __str__(self) -> str:
        return "\n".join(str(a) for a in self.assessments) or "(no approaches)"


def recommend(
    task: Task | AnalysisContext | Fingerprint,
    approaches: Iterable[type[Approach]] | None = None,
) -> Recommendation:
    """Assess every registered approach, or only `approaches`, for `task`, and rank
    them by fit and then by the number of preferences that hold."""
    fingerprint = task if isinstance(task, Fingerprint) else Fingerprint.of(task)
    chosen = Approach.registry.values() if approaches is None else approaches
    assessments = sorted(
        (approach.assess(fingerprint) for approach in chosen),
        key=lambda a: a.sort_key,
    )
    return Recommendation(fingerprint, tuple(assessments))
