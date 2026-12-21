"""`recommend`: assess every approach for a task and rank them.

recommendation = recommend(task)                   # a Task or a Fingerprint
recommendation = recommend(task, Measurement())    # measure the data too
print(recommendation)                              # every approach and why
recommendation.best                                # the suitable ones, best first
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from qewton.problems.equations import Task
from qewton.problems.fingerprint.approaches.approach import Approach, Assessment, Fit
from qewton.problems.fingerprint.features import Fingerprint
from qewton.problems.fingerprint.measures import Measurement, MeasurementFeature


@dataclass(frozen=True)
class Recommendation:
    """The assessment of every approach for one fingerprint, best first. Printed,
    it lists every assessment, then how the values were measured.

    Args:
        fingerprint: The fingerprint.
        assessments: The assessments, best first.

    Attributes:
        fingerprint (Fingerprint): The fingerprint.
        assessments (tuple of Assessment): The assessments, best first.
        best (tuple of Assessment): The assessments of the suitable approaches,
            best first.
    """

    fingerprint: Fingerprint
    assessments: tuple[Assessment, ...]

    @property
    def best(self) -> tuple[Assessment, ...]:
        return tuple(a for a in self.assessments if a.fit is not Fit.UNSUITABLE)

    def of(self, approach: type[Approach]) -> Assessment:
        """The assessment of one approach.

        Args:
            approach: The approach.

        Returns:
            Its assessment.

        Raises:
            KeyError: If the approach was not assessed.
        """
        for assessment in self.assessments:
            if assessment.approach is approach:
                return assessment
        raise KeyError(f"{approach.__name__} was not assessed.")

    def __str__(self) -> str:
        lines = [str(a) for a in self.assessments] or ["(no approaches)"]
        measured = self.fingerprint.group(MeasurementFeature.SAMPLES.group)
        if measured:
            lines += ["", "Measurement:"] + [f"  {f}" for f in measured]
        return "\n".join(lines)


def recommend(
    task: Task | Fingerprint,
    measurement: Measurement | None = None,
    approaches: Iterable[type[Approach]] | None = None,
) -> Recommendation:
    """Assess approaches for a task and rank them by fit, then by score.

    Args:
        task: The task, or its fingerprint.
        measurement: Which measures run on the values of the array data of the task
            first; none if None.
        approaches: The approaches to assess; all registered ones if None.

    Returns:
        The recommendation.

    Raises:
        ValueError: For a measurement with a fingerprint, which holds its measures
            already; pass the task instead.
    """
    if isinstance(task, Fingerprint):
        if measurement is not None:
            raise ValueError(
                "A fingerprint is measured already; pass the task to measure its data."
            )
        fingerprint = task
    else:
        fingerprint = Fingerprint.of(task, measurement)
    chosen = Approach.registry.values() if approaches is None else approaches
    assessments = sorted(
        (approach.assess(fingerprint) for approach in chosen), key=lambda a: a.sort_key
    )
    return Recommendation(fingerprint, tuple(assessments))
