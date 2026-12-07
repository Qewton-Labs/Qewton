"""recommend: assess every approach for a task and rank them.

    recommendation = recommend(task)       # a Task, an AnalysisContext or a Fingerprint
    recommendation = recommend(task, analysis=DataAnalysis())  # measure the data too
    print(recommendation)                  # every approach with its fit and reasons
    recommendation.best                    # the suitable approaches, best first

Approaches rank by their `Fit`, then by their score: the weighted evidence of their
preferences (see `Approach`).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from qewton.equations.analysis.context import AnalysisContext
from qewton.equations.model.task import Task
from qewton.fingerprint.approaches.approach import Approach, Assessment, Fit
from qewton.fingerprint.features.fingerprint import Fingerprint
from qewton.fingerprint.features.names import AnalysisFeature

if TYPE_CHECKING:
    from qewton.fingerprint.measures.analysis import DataAnalysis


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
        lines = [str(a) for a in self.assessments] or ["(no approaches)"]
        analysis = self.fingerprint.group(AnalysisFeature.SAMPLES.group)
        if analysis:
            lines += ["", "Data analysis:"] + [f"  {f}" for f in analysis]
        return "\n".join(lines)


def recommend(
    task: Task | AnalysisContext | Fingerprint,
    approaches: Iterable[type[Approach]] | None = None,
    analysis: DataAnalysis | None = None,
) -> Recommendation:
    """Assess every registered approach, or only `approaches`, for `task`, and rank
    them by fit and then by score. `analysis` measures
    the values of the samples first (see `DataAnalysis`); a fingerprint has its
    measures already, so it takes none (a ValueError)."""
    if isinstance(task, Fingerprint):
        if analysis is not None:
            raise ValueError(
                "A fingerprint is measured already; pass the task to analyse its data."
            )
        fingerprint = task
    else:
        fingerprint = Fingerprint.of(task, analysis=analysis)
    chosen = Approach.registry.values() if approaches is None else approaches
    assessments = sorted(
        (approach.assess(fingerprint) for approach in chosen),
        key=lambda a: a.sort_key,
    )
    return Recommendation(fingerprint, tuple(assessments))
