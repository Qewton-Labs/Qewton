"""CorrelationLength: the distance over which the values of a field go together.

`Correlogram` averages the correlation of the values at two points over the pairs
of points in bins of their distance, and finds where it falls off.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import prod
from typing import Any, ClassVar

import numpy as np

from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import CorrelationFeature
from qewton.fingerprint.measures.compute import Calculator
from qewton.fingerprint.measures.methods.sided import SidedMeasure
from qewton.fingerprint.measures.values import SampledFunction, SampledValues, Side


@dataclass(frozen=True, eq=False)
class Correlogram:
    """The mean correlation of the values at two points, over the pairs of points in
    bins of their distance: the center of each bin that holds a pair, and the mean
    correlation of its pairs."""

    centers: np.ndarray
    means: np.ndarray

    @classmethod
    def of(cls, distances: np.ndarray, correlation: np.ndarray, bins: int) -> Correlogram:
        """The correlogram of `bins` equal bins up to the largest of the pairwise
        `distances`, from the pairwise `correlation` of the same points."""
        upper = np.triu_indices(len(distances), 1)
        apart, together = distances[upper], correlation[upper]
        top = float(apart.max(initial=0.0))
        if top <= 0:
            return cls(np.zeros(0), np.zeros(0))
        width = top / bins
        index = np.minimum((apart / width).astype(int), bins - 1)
        counts = np.bincount(index, minlength=bins)
        sums = np.bincount(index, together, minlength=bins)
        held = counts > 0
        centers = (np.arange(bins) + 0.5) * width
        return cls(centers[held], sums[held] / counts[held])

    def falls(self, level: float, extent: float) -> float:
        """The distance where the mean correlation falls below `level`,
        interpolated linearly from a correlation of 1 at distance 0; `extent` if it
        stays above it or falls beyond."""
        before, value_before = 0.0, 1.0
        for center, value in zip(self.centers, self.means):
            if value < level:
                share = (value_before - level) / (value_before - value)
                return min(before + share * (center - before), extent)
            before, value_before = center, value
        return extent


@dataclass(frozen=True)
class CorrelationNames:
    """The features `CorrelationLength` yields for one side."""

    length: CorrelationFeature
    resolution: CorrelationFeature


class CorrelationLength(SidedMeasure[CorrelationNames]):
    """The distance over which the values of each field go together. For up to
    `POINTS` points of a field, the correlation of the values at two points across
    the drawn samples (with the mean of the samples removed), averaged over pairs
    in `BINS` bins of distance (`Correlogram`); the correlation length is where the
    average falls below `FALLS_TO`. Needs the same points in every sample, their
    positions (a grid or a geometry), and `LEAST` drawn samples or more."""

    produces = tuple(CorrelationFeature)

    SIDES: ClassVar[Mapping[Side, CorrelationNames]] = {
        Side.INPUTS: CorrelationNames(
            CorrelationFeature.INPUTS_LENGTH,
            CorrelationFeature.INPUTS_RESOLUTION,
        ),
        Side.OUTPUTS: CorrelationNames(
            CorrelationFeature.OUTPUTS_LENGTH,
            CorrelationFeature.OUTPUTS_RESOLUTION,
        ),
    }

    LEAST = 5
    POINTS: ClassVar[int] = 400
    BINS: ClassVar[int] = 20
    # The correlation below which the values at two points no longer go together.
    FALLS_TO: ClassVar[float] = float(np.exp(-1.0))

    def requirement(self) -> str:
        return (
            "needs a field with the same, known points in every sample and "
            f"{self.LEAST} or more drawn samples"
        )

    def fields(
        self, values: SampledValues, side: Side | None = None
    ) -> tuple[SampledFunction, ...]:
        return values.select(
            side, fields=True, stacked=True, placed=True, least=self.LEAST
        )

    def measure_side(
        self,
        values: SampledValues,
        fields: tuple[SampledFunction, ...],
        names: CorrelationNames,
    ) -> Iterator[Feature]:
        found = {
            f: measured
            for f in fields
            if (measured := self._length(values.calc, f, values.seed)) is not None
        }
        if not found:
            return
        lengths = {f: self.rounded(length) for f, (length, _) in found.items()}
        yield self.summarized(names.length, lengths, pick=min)
        resolutions = {f: self.rounded(points) for f, (_, points) in found.items()}
        yield self.summarized(
            names.resolution,
            resolutions,
            pick=min,
            shown={f: f"{points} points" for f, points in resolutions.items()},
        )

    def _length(
        self, calc: Calculator, function: SampledFunction, seed: int
    ) -> tuple[float, float] | None:
        """The correlation length of `function` and its points per correlation
        length; None if its values do not vary."""
        count = prod(function.stacked.shape[1:-1])
        found = self._correlation(calc, function.stacked, self._chosen(count, seed))
        if found is None:
            return None
        kept, correlation = found
        where = function.positions(kept)
        distances = np.sqrt(((where[:, None] - where[None]) ** 2).sum(axis=-1))
        length = Correlogram.of(distances, correlation, self.BINS).falls(
            self.FALLS_TO, SampledFunction.EXTENT
        )
        spacing = self._spacing(where, distances, count)
        return length, length / spacing if spacing > 0 else float("inf")

    def _chosen(self, count: int, seed: int) -> np.ndarray:
        """Up to `POINTS` of `count` points, in order, drawn with `seed`."""
        if count <= self.POINTS:
            return np.arange(count)
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(count, self.POINTS, replace=False))

    @staticmethod
    def _correlation(
        calc: Calculator, stacked: Any, chosen: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """The points among `chosen` whose values vary across the samples, and the
        correlation of the values at each two of them; None if fewer than two
        vary."""
        math = calc.math
        x = math.reshape(stacked, (stacked.shape[0], -1, stacked.shape[-1]))
        x = math.moveaxis(calc.take(math.moveaxis(x, 1, 0), chosen), 0, 1)
        x = calc.centered(x, 0)
        covariance = calc.array(math.einsum("spc,sqc->pq", x, x))
        spread = np.diag(covariance)
        keep = calc.above_round_off(spread)
        if np.count_nonzero(keep) < 2:
            return None
        scale = np.sqrt(np.outer(spread[keep], spread[keep]))
        return chosen[keep], covariance[np.ix_(keep, keep)] / scale

    @staticmethod
    def _spacing(where: np.ndarray, distances: np.ndarray, count: int) -> float:
        """The typical distance between neighbours of all `count` points, from the
        median distance of the chosen points at `where` to their nearest: those
        are sparser by (count / chosen)^(1/d) in d dimensions."""
        chosen, dimension = where.shape
        apart = distances + np.diag(np.full(chosen, np.inf))
        nearest = float(np.median(apart.min(axis=1)))
        return nearest * (chosen / count) ** (1 / dimension)
