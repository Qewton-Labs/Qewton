"""Measure: the base class of the feature extractors that read the values of samples.

A measure is a `FeatureExtractor` that runs only in a data analysis
(`DataAnalysis`), on the samples it drew (`SampledValues`). A subclass lists what it
`produces`, declares what it needs of a function it reads (`NEEDS` and `LEAST`, see
`Requirement`), and implements `measure`:

    class Extremes(Measure):
        produces = (ExtremeFeature.LARGEST,)
        NEEDS = (SampleNeed.FIELD,)

        def skip(self, values):
            return None if values.select(self.requirement) else "no field"

        def measure(self, values):
            calc = values.calc
            read = values.select(self.requirement)
            self.skipped += self.requirement.shortfalls(values.functions)
            largest = max(calc.number(calc.math.amax(f.flat)) for f in read)
            yield self.feature(ExtremeFeature.LARGEST, largest)

`skip` says why the measure cannot run on the drawn values at all (a grid-only
measure on a mesh); a function it runs without, or reads without a result, is listed
in `skipped` with the reason. Both end up in `analysis.skipped`.

Defining a measure registers it in `Measure.registry`, apart from the extractors,
so a fingerprint reads values only when a data analysis is asked for. Measures run in
the order they were registered. `rounded`, `share`, `named`, `each` and `summarized`
write measured values and their descriptions alike for every measure.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import ClassVar

from qewton.fingerprint.features import (
    Feature,
    FeatureExtractor,
    FeatureName,
    FingerprintSource,
    Needs,
)
from qewton.fingerprint.measures.requirement import Requirement, SampleNeed, Skipped
from qewton.fingerprint.measures.values import SampledFunction, SampledValues

Found = Mapping[SampledFunction, float]


class Measure(FeatureExtractor):
    """Reads features from the drawn values of the samples of a task.

    `skipped` lists the functions this measure did not read in its run, and why.
    """

    registry: ClassVar[dict[str, type[FeatureExtractor]]] = {}

    needs = (Needs.VALUES,)

    # The significant digits of a measured value, and the decimals of a share.
    DIGITS: ClassVar[int] = 4
    # What the measure needs of a function it reads, beyond finite values.
    NEEDS: ClassVar[tuple[SampleNeed, ...]] = ()
    # The fewest drawn samples of a function the measure reads.
    LEAST: ClassVar[int] = 1

    def __init__(self) -> None:
        self.skipped: list[Skipped] = []

    @classmethod
    def _validate(cls, others: dict[str, type]) -> None:
        extractors = {
            f"{other.__module__}.{name}": other
            for name, other in FeatureExtractor.registry.items()
        }
        super()._validate({**extractors, **others})

    @property
    def requirement(self) -> Requirement:
        """What a function needs for this measure to read it: `NEEDS` and `LEAST`."""
        return Requirement(self.NEEDS, self.LEAST)

    def skip(
        self, values: SampledValues  # pylint: disable=unused-argument
    ) -> str | None:
        """Why this measure cannot run on `values`; None if it can."""
        return None

    def measure(self, values: SampledValues) -> Iterator[Feature]:
        """Yield the features of `values`; called only if `skip` gives None."""
        raise NotImplementedError

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        yield from self.measure(source.values)

    @classmethod
    def rounded(cls, value: float) -> float:
        """`value` to `DIGITS` significant digits."""
        return float(f"{value:.{cls.DIGITS}g}")

    @classmethod
    def share(cls, value: float) -> float:
        """A share or score, to `DIGITS` decimals."""
        return round(float(value), cls.DIGITS) + 0.0

    def summarized(
        self,
        name: FeatureName,
        found: Found,
        pick: Callable[[Iterable[float]], float] = max,
        shown: Mapping[SampledFunction, object] | None = None,
    ) -> Feature:
        """The feature `name` with the `pick` of the values `found` per function,
        described by each function's value, or by what `shown` gives for it."""
        return self.feature(name, pick(found.values()), self.each(shown or found))
