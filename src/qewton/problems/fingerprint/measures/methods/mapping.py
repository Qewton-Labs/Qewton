"""Measures of how the outputs follow from the inputs: `Linearity` and
`LearningCurve`, both `PairedMeasure`s scored by kernel ridge regression."""

from __future__ import annotations

from collections.abc import Iterator
from typing import ClassVar

from qewton.problems.fingerprint.features import Feature, FeatureKind, FeatureName
from qewton.problems.fingerprint.measures.measure import Measure
from qewton.problems.fingerprint.measures.methods.regression import (
    GaussianKernel,
    Kernel,
    KernelRidge,
    LinearKernel,
)
from qewton.problems.fingerprint.measures.requirement import SampleNeed
from qewton.problems.fingerprint.extractors import Side
from qewton.problems.fingerprint.measures.values import SampledValues


class MappingFeature(FeatureName):
    """How well the outputs follow from the inputs on held-out samples (`Linearity`,
    `LearningCurve`); only if the samples of inputs and outputs pair up: every
    output varies along the same batch axes, and every input along one of them
    (see `Pairing`)."""

    LINEAR_SCORE = (
        "mapping.linear_score",
        FeatureKind.FLOAT,
        "The share of the variance of the outputs that a linear map from the inputs "
        "explains on held-out samples (R² of a cross-validated ridge regression; 0 "
        "if no better than the mean); near 1 for a linear operator.",
    )
    KERNEL_SCORE = (
        "mapping.kernel_score",
        FeatureKind.FLOAT,
        "The same share for a nonlinear fit (ridge regression with a Gaussian "
        "kernel); well above the linear score for a nonlinear mapping.",
    )
    GAIN = (
        "mapping.gain",
        FeatureKind.FLOAT,
        "How much the held-out score of the better fit (linear or Gaussian kernel) "
        "rises from 50% of its training samples to all of them; "
        "clearly above 0 (say 0.01) means more samples would still help.",
    )


class PairedMeasure(Measure, register=False):  # pylint: disable=abstract-method
    """A measure of how the outputs follow from the inputs: it runs only if their
    samples pair up (`SampledValues.pairing`) and every function meets the
    `requirement` on the drawn instances: the same points in every sample, and
    `LEAST` drawn instances or more. Each instance is one row: the drawn samples of
    the inputs at it, side by side, and those of the outputs."""

    NEEDS = (SampleNeed.FIXED,)
    LEAST = 10

    def skip(self, values: SampledValues) -> str | None:
        if values.pairing is None:
            return values.unpaired
        return self.requirement.reason(values.functions, values.count)

    @staticmethod
    def regression(values: SampledValues, kernel: Kernel) -> KernelRidge:
        """Kernel ridge regression from all inputs to all outputs, one row per
        drawn instance, each function scaled to unit variance."""
        pairing = values.pairing
        assert pairing is not None, "a paired measure runs on paired samples only"
        inputs, outputs = (
            [values.calc.take(f.stacked, pairing.rows_of(f)) for f in values.side(side)]
            for side in (Side.INPUTS, Side.OUTPUTS)
        )
        return KernelRidge.between(values.calc, inputs, outputs, kernel, values.seed)


class Linearity(PairedMeasure):
    """The held-out share of the variance of the outputs that ridge regression with
    a linear kernel explains."""

    produces = (MappingFeature.LINEAR_SCORE,)

    def measure(self, values: SampledValues) -> Iterator[Feature]:
        ridge = self.regression(values, LinearKernel())
        yield MappingFeature.LINEAR_SCORE.feature(
            self.share(ridge.explained()), ridge.described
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
        yield MappingFeature.KERNEL_SCORE.feature(
            self.share(scores[GaussianKernel][0]),
            ridges[GaussianKernel].described,
        )
        best = max(scores, key=lambda kind: scores[kind][0])
        full, part = scores[best]
        yield MappingFeature.GAIN.feature(
            self.share(full - part),
            f"{best.__name__}: score {self.share(full)} with all training samples, "
            f"{self.share(part)} with {self.PART:.0%} of them",
        )
