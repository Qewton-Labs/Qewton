"""Measures of how the outputs follow from the inputs: `Linearity` and
`LearningCurve`, both `PairedMeasure`s scored by kernel ridge regression."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import MappingFeature
from qewton.fingerprint.measures.compute import (
    GaussianKernel,
    Kernel,
    KernelRidge,
    LinearKernel,
)
from qewton.fingerprint.measures.measure import Measure
from qewton.fingerprint.measures.values import SampledValues, Side


class PairedMeasure(Measure, register=False):  # pylint: disable=abstract-method
    """A measure of how the outputs follow from the inputs: it runs only if their
    samples pair up (`SampledValues.pairing`), every function has the same points in
    every sample, and there are `LEAST` drawn instances or more. Each instance is
    one row: the drawn samples of the inputs at it, side by side, and those of the
    outputs."""

    LEAST = 10

    def skip(self, values: SampledValues) -> str | None:
        if values.pairing is None:
            return values.unpaired
        if len(values.select()) < len(values.functions):
            return "some drawn values are not finite"
        changing = [f for f in values.functions if f.stacked is None]
        if changing:
            return f"the points change between samples: {self.named(changing)}"
        count = values.pairing.count
        if count < self.LEAST:
            return f"needs {self.LEAST} or more drawn samples, has {count}"
        return None

    @staticmethod
    def regression(values: SampledValues, kernel: Kernel) -> KernelRidge:
        """Kernel ridge regression from all inputs to all outputs, one row per
        drawn instance, each function scaled to unit variance."""
        calc, pairing = values.calc, values.pairing
        assert pairing is not None, "a paired measure runs on paired samples only"

        def rows(side: Side) -> Any:
            return calc.scaled_rows(
                [calc.take(f.stacked, pairing.rows_of(f)) for f in values.side(side)]
            )

        inputs, outputs = rows(Side.INPUTS), rows(Side.OUTPUTS)
        matrix = kernel.of(calc, calc.gram(inputs, inputs))
        return KernelRidge(
            calc, matrix, outputs, KernelRidge.split(pairing.count, values.seed)
        )


class Linearity(PairedMeasure):
    """The held-out share of the variance of the outputs that ridge regression with
    a linear kernel explains."""

    produces = (MappingFeature.LINEAR_SCORE,)

    def measure(self, values: SampledValues) -> Iterator[Feature]:
        ridge = self.regression(values, LinearKernel())
        yield self.feature(
            MappingFeature.LINEAR_SCORE, self.share(ridge.explained()), ridge.described
        )


class LearningCurve(PairedMeasure):
    """Ridge regression with a Gaussian kernel: its held-out share of the variance
    of the outputs; and how much the score of the better of the `KERNELS` rises
    from `PART` of the training samples to all of them."""

    produces = (MappingFeature.KERNEL_SCORE, MappingFeature.GAIN)

    KERNELS: ClassVar[tuple[type[Kernel], ...]] = (GaussianKernel, LinearKernel)
    # The share of the training samples the gain starts from.
    PART: ClassVar[float] = 0.5

    def measure(self, values: SampledValues) -> Iterator[Feature]:
        ridges = {kind: self.regression(values, kind()) for kind in self.KERNELS}
        scores = {
            kind: (ridge.explained(), ridge.explained(self.PART))
            for kind, ridge in ridges.items()
        }
        yield self.feature(
            MappingFeature.KERNEL_SCORE,
            self.share(scores[GaussianKernel][0]),
            ridges[GaussianKernel].described,
        )
        best = max(scores, key=lambda kind: scores[kind][0])
        full, part = scores[best]
        yield self.feature(
            MappingFeature.GAIN,
            self.share(full - part),
            f"{best.__name__}: score {self.share(full)} with all training samples, "
            f"{self.share(part)} with {self.PART:.0%} of them",
        )
