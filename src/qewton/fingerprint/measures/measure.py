"""Measure: the base class of the feature extractors that read the values of samples.

A measure is a `FeatureExtractor` that runs only in a data analysis
(`DataAnalysis`), on the samples it drew (`SampledValues`). A subclass lists what it
`produces`, says in `skip` why it cannot run on the drawn values (a grid-only measure
on a mesh), and implements `measure`:

    class Extremes(Measure):
        produces = (ExtremeFeature.LARGEST,)

        def skip(self, values):
            return None if values.select() else "no finite values"

        def measure(self, values):
            calc = values.calc
            largest = max(calc.number(calc.math.amax(f.flat)) for f in values.select())
            yield self.feature(ExtremeFeature.LARGEST, largest)

Defining a measure registers it in `Measure.registry`, apart from the extractors,
so a fingerprint reads values only when a data analysis is asked for. Measures run in
the order they were registered. `rounded`, `share`, `named`, `each` and `summarized`
write measured values and their descriptions alike for every measure.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import ClassVar

from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import FeatureName
from qewton.fingerprint.features.source import FingerprintSource, Needs
from qewton.fingerprint.measures.values import SampledFunction, SampledValues

Found = Mapping[SampledFunction, float]


class Measure(FeatureExtractor):
    """Reads features from the drawn values of the samples of a task."""

    registry: ClassVar[dict[str, type[FeatureExtractor]]] = {}

    needs = (Needs.VALUES,)

    # The significant digits of a measured value, and the decimals of a share.
    DIGITS: ClassVar[int] = 4
    # The fewest drawn samples of a function the measure reads.
    LEAST: ClassVar[int] = 1

    @classmethod
    def _validate(cls, others: dict[str, type]) -> None:
        extractors = {
            f"{other.__module__}.{name}": other
            for name, other in FeatureExtractor.registry.items()
        }
        super()._validate({**extractors, **others})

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

    @staticmethod
    def named(functions: Iterable[SampledFunction]) -> str:
        """The names of `functions`."""
        return ", ".join(f.name for f in functions)

    @staticmethod
    def each(found: Mapping[SampledFunction, object]) -> str:
        """Each function's name with its value."""
        return "; ".join(f"{f.name}: {value}" for f, value in found.items())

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
