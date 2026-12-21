"""PodSpectrum: the principal components of the fields across the drawn samples.

`PodShares` holds the share of the variance of each principal component of the
samples of a function.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import prod
from typing import Any, ClassVar

import numpy as np

from qewton.problems.fingerprint.features import Feature, FeatureKind, FeatureName
from qewton.problems.fingerprint.measures.compute import Calculator, Spectrum
from qewton.problems.fingerprint.measures.measure import SidedMeasure
from qewton.problems.fingerprint.measures.requirement import SampleNeed
from qewton.problems.fingerprint.extractors import Side
from qewton.problems.fingerprint.measures.values import SampledFunction, SampledValues


@dataclass(frozen=True, eq=False)
class PodShares(Spectrum):
    """The variance of each principal component of the samples of a function,
    largest first, as shares of the total; empty if the samples do not vary."""

    @classmethod
    def of(cls, calc: Calculator, samples: Any) -> PodShares:
        """The shares of the samples `samples` (along the first axis), from the
        singular values of the Gram matrix of the centered samples, which has one row
        per sample."""
        rows = calc.centered(calc.rows(samples))
        _, values, _ = calc.backend.linalg.svd(calc.gram(rows, rows))
        shares = np.clip(calc.array(values), 0.0, None)
        total = shares.sum()
        return cls(shares / total if total > 0 else np.zeros(0))


class PodFeature(FeatureName):
    """The POD spectrum of the sampled fields (`PodSpectrum`): how many principal
    components across the drawn samples hold `LEVEL` of the variance of a field
    (`SidedMeasure.LEVEL`). Few modes favour PCA-Net and other linear reductions.
    The rank share compares them with the most there could be, so it reads the same
    in any dimension and at any resolution. Only fields with the same points in
    every sample count; absent for a side without one."""

    INPUTS_MODES = (
        "pod.inputs.modes",
        FeatureKind.INT,
        "The most POD modes any input field needs for 99% of its variance.",
    )
    INPUTS_RANK_SHARE = (
        "pod.inputs.rank_share",
        FeatureKind.FLOAT,
        "The largest share of its possible rank that an input field needs for "
        "99% of its variance: its modes over min(drawn samples - 1, "
        "values per sample). Near 0 for a field of low rank, 1 if no low rank shows.",
    )
    INPUTS_RESOLVED = (
        "pod.inputs.resolved",
        FeatureKind.BOOL,
        "Whether the drawn samples resolve the input modes: at least "
        "2 times as many samples as modes for every input "
        "field. If not, the count is a lower bound and more samples are needed to "
        "tell.",
    )
    OUTPUTS_MODES = (
        "pod.outputs.modes",
        FeatureKind.INT,
        "The most POD modes any output field needs for 99% of its variance.",
    )
    OUTPUTS_RANK_SHARE = (
        "pod.outputs.rank_share",
        FeatureKind.FLOAT,
        "The largest share of its possible rank that an output field needs for "
        "99% of its variance (see `pod.inputs.rank_share`).",
    )
    OUTPUTS_RESOLVED = (
        "pod.outputs.resolved",
        FeatureKind.BOOL,
        "Whether the drawn samples resolve the output modes: at least "
        "2 times as many samples as modes for every output "
        "field.",
    )


class PodSpectrum(SidedMeasure):
    """The principal components of each field with the same points in every sample,
    from the singular values of the Gram matrix of its centered samples (one row
    per sample, so the cost grows with the points only linearly). The rank share
    divides the modes by the most the drawn samples could show (`possible`)."""

    produces = tuple(PodFeature)

    NEEDS = (SampleNeed.FIELD, SampleNeed.FIXED)
    LEAST = 2
    # The fewest drawn samples per mode that resolve the modes.
    SAMPLES_PER_MODE: ClassVar[int] = 2

    def measure_side(
        self,
        values: SampledValues,
        functions: tuple[SampledFunction, ...],
        side: Side,
    ) -> Iterator[Feature]:
        counts = {
            f: PodShares.of(values.calc, f.stacked).modes(self.LEVEL) for f in functions
        }
        yield self.summarized(
            self.name(side, "MODES"),
            counts,
            shown={f: f"{n} of {f.count} samples" for f, n in counts.items()},
        )
        yield self.summarized(
            self.name(side, "RANK_SHARE"),
            {f: self.share(n / self.possible(f)) for f, n in counts.items()},
            shown={f: f"{n} of {self.possible(f)} modes" for f, n in counts.items()},
        )
        unresolved = [f for f, n in counts.items() if self.SAMPLES_PER_MODE * n > f.count]
        yield self.name(side, "RESOLVED").feature(
            not unresolved,
            (
                f"fewer than {self.SAMPLES_PER_MODE} samples per mode: "
                f"{self.named(unresolved)}"
                if unresolved
                else f"at least {self.SAMPLES_PER_MODE} samples per mode"
            ),
        )

    @staticmethod
    def possible(function: SampledFunction) -> int:
        """The most principal components the drawn samples of `function` can show:
        one fewer than their number, as their mean is removed, or the values of one
        sample if those are fewer."""
        return min(function.count - 1, prod(function.stacked.shape[1:]))
