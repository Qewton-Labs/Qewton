"""`Measurement`: which measures run on the values of the array data of a task, and
on how many samples.

    Fingerprint.of(task, Measurement())                       # every measure, 100 samples
    Fingerprint.of(task, Measurement(samples=500, measures=[PodSpectrum]))

The features of the measures follow those of the extractors; the `measurement.*`
features come last: how many samples were used, the backend, which measures ran,
and which could not run or did not read some of the functions, with the reasons.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from qewton.backends import ComputingBackend
from qewton.problems.equations import Task
from qewton.problems.fingerprint.extractors import sides
from qewton.problems.fingerprint.features import Feature, FeatureKind, FeatureName
from qewton.problems.fingerprint.measures.measure import Measure
from qewton.problems.fingerprint.measures.values import SampledValues


class MeasurementFeature(FeatureName):
    """How a measurement ran (`Measurement`); these come last."""

    SAMPLES = (
        "measurement.samples",
        FeatureKind.INT,
        "The number of samples the measures used, at most the number asked for: the "
        "drawn instances if inputs and outputs pair up, else the fewest drawn of any "
        "function.",
    )
    BACKEND = (
        "measurement.backend",
        FeatureKind.CATEGORY,
        'The computing backend of the measures, e.g. "NumPyBackend".',
    )
    MEASURES = (
        "measurement.measures",
        FeatureKind.CATEGORIES,
        "The measures that ran, by class name.",
    )
    SKIPPED = (
        "measurement.skipped",
        FeatureKind.CATEGORIES,
        "The measures that could not run, or ran without reading some functions, by "
        "class name; the reasons are in `why`.",
    )


@dataclass(frozen=True)
class Measurement:
    """Which measures run on the array data of the inputs and outputs of a task, and
    on how many samples.

    Args:
        samples: The most samples drawn of each function, without replacement; the
            most instances if inputs and outputs pair up.
        measures: The measure classes to run; every registered one if None.
        seed: Fixes the draw and the folds of the regressions.
        backend: Computes the measures; that of the data if None, numpy if the
            functions use different ones.

    Attributes:
        samples (int): The most samples.
        measures (tuple of type or None): The measures asked for.
        seed (int): The seed.
        backend (type of ComputingBackend or None): The backend.
        chosen (tuple of type): The measures that run.

    Raises:
        ValueError: For fewer than one sample or a negative seed.
        TypeError: For a measure that is no `Measure` class, or a backend that is no
            `ComputingBackend` class.
    """

    samples: int = 100
    measures: tuple[type[Measure], ...] | None = None
    seed: int = 0
    backend: type[ComputingBackend] | None = None

    def __post_init__(self):
        if not _count(self.samples) or self.samples < 1:
            raise ValueError(
                f"A measurement needs one sample or more, got {self.samples!r}."
            )
        if not _count(self.seed) or self.seed < 0:
            raise ValueError(
                f"The seed of a measurement is an int of 0 or more, got {self.seed!r}."
            )
        if self.backend is not None and not _subclass(self.backend, ComputingBackend):
            raise TypeError(
                "`backend` must be a ComputingBackend class, e.g. NumPyBackend, got "
                f"{self.backend!r}."
            )
        if self.measures is not None:
            measures = tuple(self.measures)
            wrong = [m for m in measures if not _subclass(m, Measure)]
            if wrong:
                listed = ", ".join(map(repr, wrong))
                raise TypeError(f"`measures` must be Measure classes, got {listed}.")
            object.__setattr__(self, "measures", measures)

    @property
    def chosen(self) -> tuple[type[Measure], ...]:
        if self.measures is None:
            return tuple(Measure.registry.values())  # type: ignore[arg-type]
        return self.measures

    def features(self, task: Task) -> tuple[Feature, ...]:
        """The features of the chosen measures on a task, then the `measurement.*`
        features.

        Args:
            task: The task.

        Returns:
            tuple of Feature: The features.
        """
        found = sides(task)
        values = None
        if any(found.values()):
            values = SampledValues.draw(task, self.samples, self.seed, self.backend)
        features: list[Feature] = []
        ran: list[str] = []
        skipped: dict[str, str] = {}
        for kind in self.chosen:
            measure = kind(values)
            reason = (
                measure.skip(values) if values else "no input or output has array data"
            )
            if reason:
                skipped[kind.__name__] = reason
                continue
            features += measure.run(task)
            ran.append(kind.__name__)
            if measure.skipped:
                skipped[kind.__name__] = "; ".join(map(str, measure.skipped))
        return (*features, *self._summary(values, ran, skipped))

    def _summary(
        self, values: SampledValues | None, ran: list[str], skipped: dict[str, str]
    ) -> Iterator[Feature]:
        # How the measurement ran.
        if values is None:
            yield MeasurementFeature.SAMPLES.feature(
                0, "no input or output has array data"
            )
        else:
            yield MeasurementFeature.SAMPLES.feature(values.count, self._drawn(values))
            yield MeasurementFeature.BACKEND.feature(values.backend.__name__)
        yield MeasurementFeature.MEASURES.feature(ran)
        yield MeasurementFeature.SKIPPED.feature(
            list(skipped), "; ".join(f"{name}: {why}" for name, why in skipped.items())
        )

    def _drawn(self, values: SampledValues) -> str:
        # How many samples of each function were drawn, of how many.
        text = "; ".join(f"{f.name}: {f.count} of {f.total}" for f in values.functions)
        if values.pairing is not None:
            text += f"; {values.pairing.count} paired instances"
        return f"{text}; drawn with seed {self.seed}"


def _count(value: object) -> bool:
    # Whether a value is an int, not a bool.
    return isinstance(value, int) and not isinstance(value, bool)


def _subclass(value: object, base: type) -> bool:
    # Whether a value is a subclass of `base`.
    return isinstance(value, type) and issubclass(value, base)
