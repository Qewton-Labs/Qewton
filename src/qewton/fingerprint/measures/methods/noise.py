"""NoiseLevel: the noise of the fields on grids, from differences of neighbours."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from math import comb
from typing import ClassVar

import numpy as np

from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import NoiseFeature
from qewton.fingerprint.measures.compute import Calculator
from qewton.fingerprint.measures.methods.sided import SidedMeasure
from qewton.fingerprint.measures.values import SampledFunction, SampledValues, Side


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

    ORDERS: ClassVar[int] = 4

    def requirement(self) -> str:
        return "needs a field on a grid with two or more points along an axis"

    def fields(
        self, values: SampledValues, side: Side | None = None
    ) -> tuple[SampledFunction, ...]:
        return tuple(
            f
            for f in values.select(side, grid=True)
            if any(self._orders(f.stacked.shape[axis]) for axis in f.grid_axes)
        )

    def measure_side(
        self,
        values: SampledValues,
        fields: tuple[SampledFunction, ...],
        names: NoiseFeature,
    ) -> Iterator[Feature]:
        yield self.summarized(
            names, {f: self.share(self._level(values.calc, f)) for f in fields}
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
            for axis in function.grid_axes
            for order in self._orders(function.stacked.shape[axis])
        )
        return float(np.sqrt(noise / variance))
