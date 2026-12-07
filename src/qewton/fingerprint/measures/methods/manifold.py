"""IntrinsicDimension: the dimension of the set the samples of a function lie on,
and whether that set is curved."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import ManifoldFeature
from qewton.fingerprint.measures.compute import Calculator
from qewton.fingerprint.measures.methods.sided import SidedMeasure
from qewton.fingerprint.measures.values import SampledFunction, SampledValues, Side


@dataclass(frozen=True)
class ManifoldNames:
    """The features `IntrinsicDimension` yields for one side."""

    dimension: ManifoldFeature
    curved: ManifoldFeature


class IntrinsicDimension(SidedMeasure[ManifoldNames]):
    """The dimension of the set the samples of each function lie on, by TwoNN: for
    each drawn sample the ratio of the distances to its second and first nearest
    neighbour, whose logarithm has mean 1/d on a set of dimension d. Compared with
    the principal components for `LEVEL` of the variance, it tells a curved set
    (more components than `flat_modes`) from a flat one. Needs the same points in
    `LEAST` or more drawn samples."""

    produces = tuple(ManifoldFeature)

    SIDES: ClassVar[Mapping[Side, ManifoldNames]] = {
        Side.INPUTS: ManifoldNames(
            ManifoldFeature.INPUTS_DIMENSION, ManifoldFeature.INPUTS_CURVED
        ),
        Side.OUTPUTS: ManifoldNames(
            ManifoldFeature.OUTPUTS_DIMENSION, ManifoldFeature.OUTPUTS_CURVED
        ),
    }

    LEAST = 10
    # The fewest samples with a distinct nearest neighbour an estimate needs.
    DISTINCT: ClassVar[int] = 3

    def requirement(self) -> str:
        return (
            f"needs a function with the same points in {self.LEAST} or more drawn samples"
        )

    def fields(
        self, values: SampledValues, side: Side | None = None
    ) -> tuple[SampledFunction, ...]:
        return values.select(side, stacked=True, least=self.LEAST)

    def measure_side(
        self,
        values: SampledValues,
        fields: tuple[SampledFunction, ...],
        names: ManifoldNames,
    ) -> Iterator[Feature]:
        calc = values.calc
        found = {
            f: dimension
            for f in fields
            if (dimension := self.dimension(calc, f.stacked)) is not None
        }
        if not found:
            return
        yield self.summarized(
            names.dimension, {f: self.rounded(d) for f, d in found.items()}
        )
        modes = {f: self.pod_modes(calc, f) for f in found}
        bent = [f for f, d in found.items() if modes[f] > self.flat_modes(d)]
        yield self.feature(
            names.curved,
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
        from them."""
        rows = calc.centered(calc.rows(samples))
        squared = calc.array(calc.squared_distances(calc.gram(rows, rows)))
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
