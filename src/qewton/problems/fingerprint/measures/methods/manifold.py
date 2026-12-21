"""IntrinsicDimension: the dimension of the set the samples of a function lie on,
and whether that set is curved."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

import numpy as np

from qewton.problems.fingerprint.features import Feature, FeatureKind, FeatureName
from qewton.problems.fingerprint.measures.compute import Calculator
from qewton.problems.fingerprint.measures.methods.pod import PodShares
from qewton.problems.fingerprint.measures.measure import SidedMeasure
from qewton.problems.fingerprint.measures.requirement import SampleNeed, Skipped
from qewton.problems.fingerprint.extractors import Side
from qewton.problems.fingerprint.measures.values import SampledFunction, SampledValues


class ManifoldFeature(FeatureName):
    """The dimension of the set the samples of each function lie on
    (`IntrinsicDimension`), from the distances of each sample to its two nearest
    neighbours (TwoNN), compared with the principal components a linear reduction
    needs. Absent for a side without a function of `IntrinsicDimension.LEAST` or
    more drawn samples with the same points in each."""

    INPUTS_DIMENSION = (
        "manifold.inputs.dimension",
        FeatureKind.FLOAT,
        "The largest intrinsic dimension of the samples of an input: about the "
        "number of parameters that make the samples, whatever the number of "
        "points.",
    )
    INPUTS_CURVED = (
        "manifold.inputs.curved",
        FeatureKind.BOOL,
        "Whether the samples of an input lie on a curved set: they need more "
        "principal components for 99% of their variance than a "
        "flat set of their intrinsic dimension can hold (`flat_modes`). Moving "
        "fronts and transport do this; a linear reduction (PCA) then needs many "
        "modes, a nonlinear one fewer.",
    )
    OUTPUTS_DIMENSION = (
        "manifold.outputs.dimension",
        FeatureKind.FLOAT,
        "The largest intrinsic dimension of the samples of an output.",
    )
    OUTPUTS_CURVED = (
        "manifold.outputs.curved",
        FeatureKind.BOOL,
        "Whether the samples of an output lie on a curved set, as for the inputs.",
    )


class IntrinsicDimension(SidedMeasure):
    """The dimension of the set the samples of each function lie on, by TwoNN: for
    each drawn sample the ratio of the distances to its second and first nearest
    neighbour, whose logarithm has mean 1/d on a set of dimension d. Compared with
    the principal components for `LEVEL` of the variance, it tells a curved set
    (more components than `flat_modes`) from a flat one. Needs the same points in
    `LEAST` or more drawn samples."""

    produces = tuple(ManifoldFeature)

    NEEDS = (SampleNeed.FIXED,)
    LEAST = 10
    # The fewest samples with a distinct nearest neighbour an estimate needs.
    DISTINCT: ClassVar[int] = 3

    def measure_side(
        self,
        values: SampledValues,
        functions: tuple[SampledFunction, ...],
        side: Side,
    ) -> Iterator[Feature]:
        calc = values.calc
        dimensions = {f: self.dimension(calc, f.stacked) for f in functions}
        self.skipped += [
            Skipped(
                f.name,
                f"fewer than {self.DISTINCT} samples have a nearest neighbour apart "
                "from them, or none has its second nearest farther away",
            )
            for f, d in dimensions.items()
            if d is None
        ]
        found = {f: d for f, d in dimensions.items() if d is not None}
        if not found:
            return
        yield self.summarized(
            self.name(side, "DIMENSION"), {f: self.rounded(d) for f, d in found.items()}
        )
        modes = {f: PodShares.of(calc, f.stacked).modes(self.LEVEL) for f in found}
        bent = [f for f, d in found.items() if modes[f] > self.flat_modes(d)]
        yield self.name(side, "CURVED").feature(
            bool(bent),
            self.each(
                {
                    f: f"{modes[f]} modes for dimension {self.rounded(d)}"
                    for f, d in found.items()
                }
            ),
        )

    @staticmethod
    def flat_modes(dimension: float) -> float:
        """The most principal components the samples of a set of `dimension` need
        without counting as curved: a set of dimension d fits into 2d + 1 linear
        dimensions (Whitney)."""
        return 2 * dimension + 1

    @classmethod
    def dimension(cls, calc: Calculator, samples: Any) -> float | None:
        """The TwoNN estimate of the dimension of the set of `samples` (along the
        first axis); None if fewer than `DISTINCT` have a nearest neighbour apart
        from them, or none has its second nearest neighbour farther away."""
        squared = calc.pairwise_squared(calc.rows(samples))
        largest = squared.max(initial=0.0)
        np.fill_diagonal(squared, np.inf)
        first, second = np.sort(squared, axis=1)[:, :2].T
        distinct = first > calc.ROUND_OFF * largest
        if np.count_nonzero(distinct) < cls.DISTINCT:
            return None
        # Half the logarithm of the ratio of squared distances.
        logs = np.log(second[distinct] / first[distinct]) / 2
        total = float(logs.sum())
        return np.count_nonzero(distinct) / total if total > 0 else None
