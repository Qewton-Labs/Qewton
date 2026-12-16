"""ValueRanges: whether the drawn values are finite, which functions are constant,
and how far apart the scales of their components are."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from qewton.fingerprint.features import Feature, FeatureKind, FeatureName
from qewton.fingerprint.measures.compute import Calculator
from qewton.fingerprint.measures.measure import Measure
from qewton.fingerprint.measures.requirement import SampleNeed
from qewton.fingerprint.measures.values import SampledFunction, SampledValues


class ValueFeature(FeatureName):
    """The values of the sampled functions (`ValueRanges`); only with a data
    analysis (`DataAnalysis`), measured on the drawn samples."""

    FINITE = (
        "values.finite",
        FeatureKind.BOOL,
        "Whether every drawn value is finite (no NaN or infinity); the other "
        "measures leave out functions that are not.",
    )
    CONSTANT = (
        "values.constant",
        FeatureKind.INT,
        "The number of sampled functions that are the same in every drawn sample; a "
        "constant input carries no information. Only functions with "
        "{extractor.LEAST} or more drawn samples count.",
    )
    SCALE_RATIO = (
        "values.scale_ratio",
        FeatureKind.FLOAT,
        "The largest standard deviation of a component of the sampled functions "
        "over the smallest (over samples and points, constant components left "
        "out); a large ratio calls for normalizing each one.",
    )


class ValueRanges(Measure):
    """Whether every drawn value is finite, which functions are the same in every
    sample (of those with `LEAST` or more), and the ratio of the largest to the
    smallest scale of a component."""

    produces = tuple(ValueFeature)

    # What a function needs to tell whether it changes: the same points in its
    # drawn samples, and LEAST of them.
    NEEDS = (SampleNeed.FIXED,)
    LEAST = 2

    def measure(self, values: SampledValues) -> Iterator[Feature]:
        broken = [f for f in values.functions if not f.finite]
        yield self.feature(
            ValueFeature.FINITE,
            not broken,
            (
                f"not finite: {self.named(broken)}"
                if broken
                else "every drawn value is finite"
            ),
        )
        yield self._constant(values)
        yield self._scale_ratio(values.calc, values.select())

    def _constant(self, values: SampledValues) -> Feature:
        """The number of functions that are the same in every drawn sample."""
        varied = values.select(self.requirement)
        self.skipped += self.requirement.shortfalls(values.functions)
        constant = [f for f in varied if self._unchanged(values.calc, f)]
        if constant:
            why = self.named(constant)
        elif values.count < self.LEAST:
            why = f"fewer than {self.LEAST} drawn samples, so nothing to compare"
        else:
            why = "every function changes between samples"
        return self.feature(ValueFeature.CONSTANT, len(constant), why)

    @staticmethod
    def _unchanged(calc: Calculator, function: SampledFunction) -> bool:
        """Whether the function is the same in every drawn sample."""
        math = calc.math
        spread = calc.number(math.amax(math.std(function.stacked, axis=0)))
        size = calc.number(math.amax(math.abs(function.stacked)))
        return spread <= calc.ROUND_OFF * size

    def _scale_ratio(
        self, calc: Calculator, functions: tuple[SampledFunction, ...]
    ) -> Feature:
        """The largest standard deviation of a varying component over the smallest."""
        scales = self._scales(calc, functions)
        spreads = np.array(list(scales.values()))
        varying = {
            label: float(spread)
            for label, spread, kept in zip(scales, spreads, calc.above_round_off(spreads))
            if kept
        }
        if len(varying) < 2:
            why = (
                f"one varying component, {next(iter(varying))}"
                if varying
                else "no component varies"
            )
            return self.feature(ValueFeature.SCALE_RATIO, 1.0, why)
        high = max(varying, key=varying.__getitem__)
        low = min(varying, key=varying.__getitem__)
        return self.feature(
            ValueFeature.SCALE_RATIO,
            self.rounded(varying[high] / varying[low]),
            f"standard deviation of {high}: {self.rounded(varying[high])}, of {low}: "
            f"{self.rounded(varying[low])}",
        )

    @staticmethod
    def _scales(
        calc: Calculator, functions: tuple[SampledFunction, ...]
    ) -> dict[str, float]:
        """The standard deviation of each component of `functions` over the samples
        and points, by the function's name, indexed if it has several."""
        scales = {}
        for function in functions:
            spreads = calc.array(calc.math.std(function.flat, axis=0))
            for i, spread in enumerate(spreads):
                label = function.name if len(spreads) == 1 else f"{function.name}[{i}]"
                scales[label] = float(spread)
        return scales
