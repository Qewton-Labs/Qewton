"""NoiseLevel: the noise of the fields on grids, from differences of neighbours."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from math import comb
from typing import ClassVar

import numpy as np

from qewton.fingerprint.features import Feature, FeatureKind, FeatureName
from qewton.fingerprint.measures.compute import Calculator
from qewton.fingerprint.measures.methods.sided import SidedMeasure
from qewton.fingerprint.measures.requirement import SampleNeed
from qewton.fingerprint.measures.values import SampledFunction, SampledValues, Side


class NoiseFeature(FeatureName):
    """An estimate of the noise in the sampled fields on grids (`NoiseLevel`), from
    differences between neighbours; absent for a side without a field on a grid."""

    INPUTS_LEVEL = (
        "noise.inputs.level",
        FeatureKind.FLOAT,
        "The noise of the noisiest input field relative to its variation: the "
        "standard deviation estimated from differences of order 1 to "
        "{extractor.ORDERS} along its grid axes, the smallest estimate, over the "
        "standard deviation of the field. An upper bound, as roughness of the field "
        "counts as noise.",
    )
    OUTPUTS_LEVEL = (
        "noise.outputs.level",
        FeatureKind.FLOAT,
        "The noise of the noisiest output field relative to its variation, "
        "estimated in the same way.",
    )


class NoiseLevel(SidedMeasure[NoiseFeature]):
    """The noise of each field on a grid relative to its variation. For white noise
    of variance s², a difference of order m between neighbours has variance
    C(2m, m) s², and a field adds to it, the less the smoother it is; so each order
    and grid axis bounds the noise from above, and the smallest bound of the orders
    1 to `ORDERS` is the estimate."""

    produces = tuple(NoiseFeature)

    SIDES: ClassVar[Mapping[Side, NoiseFeature]] = {
        Side.INPUTS: NoiseFeature.INPUTS_LEVEL,
        Side.OUTPUTS: NoiseFeature.OUTPUTS_LEVEL,
    }

    NEEDS = (SampleNeed.GRID, SampleNeed.NEIGHBOURS)
    ORDERS: ClassVar[int] = 4

    def measure_side(
        self,
        values: SampledValues,
        functions: tuple[SampledFunction, ...],
        names: NoiseFeature,
    ) -> Iterator[Feature]:
        yield self.summarized(
            names, {f: self.share(self._level(values.calc, f)) for f in functions}
        )

    def _orders(self, size: int) -> range:
        """The orders of difference up to `ORDERS` along an axis of `size` points;
        order m needs m + 1 points."""
        return range(1, min(self.ORDERS, size - 1) + 1)

    def _level(self, calc: Calculator, function: SampledFunction) -> float:
        """The noise of `function` over the standard deviation of its values."""
        math = calc.math
        x = calc.centered(function.stacked, function.grid_axes)
        variance = calc.number(math.mean(math.square(x)))
        if variance <= 0:
            return 0.0
        noise = min(
            calc.number(math.mean(math.square(math.diff(x, order, axis))))
            / comb(2 * order, order)
            for axis, size in zip(function.grid_axes, function.grid_shape)
            for order in self._orders(size)
        )
        return float(np.sqrt(noise / variance))
