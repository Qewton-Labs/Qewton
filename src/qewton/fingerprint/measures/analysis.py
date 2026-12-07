"""DataAnalysis: measures on a subsample of the data of a task, run on request.

    from qewton.fingerprint import DataAnalysis, Fingerprint, PodSpectrum, recommend

    Fingerprint.of(task, analysis=DataAnalysis())             # every measure, 100 samples
    recommend(task, analysis=DataAnalysis(samples=500, measures=[PodSpectrum]))

A fingerprint without an analysis reads only the shapes of the data. With one, the
measures' features follow those of the extractors, and the `analysis.*` features
come last: how many samples were used, the backend, and which measures ran or were
skipped, with the reasons.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from qewton.backends import ComputingBackend
from qewton.equations.analysis.context import AnalysisContext
from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import AnalysisFeature
from qewton.fingerprint.features.source import FingerprintSource, Needs
from qewton.fingerprint.measures.measure import Measure
from qewton.fingerprint.measures.values import SampledValues


@dataclass(frozen=True)
class DataAnalysis:
    """Which measures run on the data of a task, and on how many samples.

    `samples` is the number of samples drawn of each function, without replacement
    (all of them if there are fewer); functions with as many samples draw the same
    ones, so pairs stay pairs. `measures` are the measure classes to run, by default
    every registered one (`Measure.registry`). `seed` fixes the draw and the folds.
    `backend` computes the measures; by default the backend of the data, numpy if
    the functions use different ones.

    Raises ValueError for fewer than one sample, and TypeError for a measure that is
    not a `Measure` class.
    """

    samples: int = 100
    measures: tuple[type[Measure], ...] | None = None
    seed: int = 0
    backend: type[ComputingBackend] | None = None

    def __post_init__(self):
        if (
            isinstance(self.samples, bool)
            or not isinstance(self.samples, int)
            or self.samples < 1
        ):
            raise ValueError(
                f"A data analysis needs one sample or more, got {self.samples!r}."
            )
        if self.measures is not None:
            if not isinstance(self.measures, Iterable):
                raise TypeError("`measures` must be a list of Measure classes.")
            measures = tuple(self.measures)
            wrong = [
                m
                for m in measures
                if not (isinstance(m, type) and issubclass(m, Measure))
            ]
            if wrong:
                raise TypeError(
                    "`measures` must be Measure classes, got "
                    f"{', '.join(repr(m) for m in wrong)}."
                )
            object.__setattr__(self, "measures", measures)

    @property
    def chosen(self) -> tuple[type[Measure], ...]:
        """The measures to run: `measures`, or every registered one."""
        if self.measures is None:
            return tuple(Measure.registry.values())  # type: ignore[arg-type]
        return self.measures

    def draw(self, ctx: AnalysisContext) -> SampledValues:
        """The samples this analysis draws from the task of `ctx`."""
        return SampledValues.draw(ctx, self.samples, self.seed, self.backend)

    def features(self, source: FingerprintSource) -> tuple[Feature, ...]:
        """The features of the chosen measures on `source`, then the `analysis.*`
        features."""
        values = source.values if source.has(Needs.VALUES) else None
        found: list[Feature] = []
        ran: list[str] = []
        skipped: dict[str, str] = {}
        for kind in self.chosen:
            measure = kind()
            reason = "the task has no samples" if values is None else measure.skip(values)
            if reason:
                skipped[kind.__name__] = reason
                continue
            found += measure.run(source)
            ran.append(kind.__name__)
        found += AnalysisSummary(self, values, ran, skipped).run(source)
        return tuple(found)


class AnalysisSummary(FeatureExtractor, register=False):
    """The `analysis.*` features of one run of a data analysis."""

    produces = tuple(AnalysisFeature)

    def __init__(
        self,
        analysis: DataAnalysis,
        values: SampledValues | None,
        ran: list[str],
        skipped: dict[str, str],
    ) -> None:
        self.analysis = analysis
        self.values = values
        self.ran = ran
        self.skipped = skipped

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        values = self.values
        if values is None:
            yield self.feature(AnalysisFeature.SAMPLES, 0, "the task has no samples")
        else:
            yield self.feature(AnalysisFeature.SAMPLES, values.count, self._drawn(values))
            yield self.feature(AnalysisFeature.BACKEND, values.backend.__name__)
        yield self.feature(AnalysisFeature.MEASURES, self.ran)
        yield self.feature(
            AnalysisFeature.SKIPPED,
            list(self.skipped),
            "; ".join(f"{name}: {reason}" for name, reason in self.skipped.items()),
        )

    def _drawn(self, values: SampledValues) -> str:
        """How many samples were drawn of how many, per function if they differ."""
        drawn = {(f.count, f.layout.count) for f in values.functions}
        asked, seed = self.analysis.samples, self.analysis.seed
        if len(drawn) > 1:
            each = "; ".join(
                f"{f.name}: {f.count} of {f.layout.count}" for f in values.functions
            )
            if values.pairing is not None:
                each += f"; {values.pairing.count} paired instances"
            return f"{each}; drawn with seed {seed}"
        ((count, total),) = drawn
        if count < total:
            return f"{count} of {total} samples, drawn with seed {seed}"
        if total < asked:
            every = "the one sample" if total == 1 else f"all {total} samples"
            return f"{every}, fewer than the {asked} asked for"
        return f"all {total} samples"
