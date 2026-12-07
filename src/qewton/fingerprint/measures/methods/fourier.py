"""FourierSpectrum: the energy per wavenumber of the fields on grids, how fast it
decays, and whether the fields continue periodically.

`GridSpectra` computes an `AxisSpectrum` per grid axis of a field; the spectrum
reads off the modes, the tail and the decay of the energy along its axis.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from qewton.fingerprint.features.domains import Regularity
from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import FourierFeature
from qewton.fingerprint.measures.compute import Calculator
from qewton.fingerprint.measures.methods.sided import SidedMeasure
from qewton.fingerprint.measures.values import SampledFunction, SampledValues, Side


@dataclass(frozen=True, eq=False)
class AxisSpectrum:
    """The shares of the energy of a field at the wavenumbers |k| = 0, 1, ..., N // 2
    along one grid axis of N points, averaged over the samples and components;
    empty if the field does not vary."""

    # Shares of the energy below this are taken as round-off.
    FLOOR: ClassVar[float] = 1e-10
    # The decay is fitted over the wavenumbers between these shares of the highest,
    # high enough for the smoothness to show, below those aliasing flattens.
    FIT_FROM: ClassVar[float] = 1 / 8
    FIT_TO: ClassVar[float] = 1 / 2
    # The fewest wavenumbers a decay is fitted over.
    FIT_POINTS: ClassVar[int] = 3
    # The tail holds the energy above this share of the highest wavenumber.
    TAIL_FROM: ClassVar[float] = 1 / 2

    shares: np.ndarray

    @property
    def wavenumbers(self) -> np.ndarray:
        """The wavenumber |k| of each share."""
        return np.arange(len(self.shares))

    @property
    def highest(self) -> int:
        """The highest wavenumber the grid resolves, N // 2."""
        return len(self.shares) - 1

    def modes(self, level: float) -> int:
        """The leading wavenumbers that hold `level` of the energy."""
        return Calculator.needed(self.shares, level)

    def mode_share(self, level: float) -> float:
        """`modes` as a share of the wavenumbers the grid resolves."""
        return self.modes(level) / len(self.shares) if len(self.shares) else 0.0

    def tail(self) -> float:
        """The share of the energy above `TAIL_FROM` of the highest wavenumber."""
        return float(self.shares[self.wavenumbers > self.highest * self.TAIL_FROM].sum())

    def decay(self) -> float | None:
        """The exponent p of a decay of the shares as k^-p, fitted on a log-log
        scale over the wavenumbers from `FIT_FROM` to `FIT_TO` of the highest where
        the share is above `FLOOR`; None if fewer than `FIT_POINTS` are."""
        k = self.wavenumbers
        fitted = (
            (k >= max(1, int(self.highest * self.FIT_FROM)))
            & (k <= int(self.highest * self.FIT_TO))
            & (self.shares > self.FLOOR)
        )
        if np.count_nonzero(fitted) < self.FIT_POINTS:
            return None
        slope = np.polyfit(np.log(k[fitted]), np.log(self.shares[fitted]), 1)[0]
        return float(-slope)


@dataclass(frozen=True)
class GridSpectra:
    """The `AxisSpectrum` of each grid axis of a field, from the FFT of its samples
    with the mean of each removed, computed on the backend of `calc`. A windowed
    spectrum is that of the samples times `window`, which vanishes smoothly at the
    ends of each axis, so the ends do not count as a jump."""

    # The power of the sine the window is made of.
    WINDOW_POWER: ClassVar[int] = 4

    calc: Calculator

    def of(
        self, function: SampledFunction, window: bool = False
    ) -> tuple[AxisSpectrum, ...]:
        """The spectrum of `function` along each of its grid axes; windowed if
        `window`."""
        calc, math = self.calc, self.calc.math
        axes = function.grid_axes
        sizes = tuple(function.stacked.shape[axis] for axis in axes)
        x = calc.centered(function.stacked, axes)
        if window:
            x = x * calc.constant(self.window(tuple(x.shape), axes), x)
        energy = math.square(math.abs(math.rfftn(x, dim=axes)))
        energy = math.mean(energy, axis=(0, len(x.shape) - 1))
        energy = energy * calc.constant(self._halved_weights(sizes[-1]), energy)
        total = calc.number(math.sum(energy))
        if total <= 0:
            return tuple(AxisSpectrum(np.zeros(0)) for _ in axes)
        return tuple(
            AxisSpectrum(self._marginal(energy, i, sizes) / total)
            for i in range(len(axes))
        )

    @classmethod
    def window(cls, shape: tuple[int, ...], axes: tuple[int, ...]) -> np.ndarray:
        """sin(pi n / (N - 1))^WINDOW_POWER along each of `axes` of a tensor of
        `shape` (1 along the others): it vanishes at both ends with its first
        WINDOW_POWER - 1 derivatives."""
        found = np.ones([1] * len(shape))
        for axis in axes:
            n = shape[axis]
            along = np.sin(np.pi * np.arange(n) / max(n - 1, 1)) ** cls.WINDOW_POWER
            found = found * along.reshape(
                [n if i == axis else 1 for i in range(len(shape))]
            )
        return found

    def _marginal(self, energy: object, axis: int, sizes: tuple[int, ...]) -> np.ndarray:
        """The energy along grid axis `axis` of the spectrum, summed over the other
        grid axes and over k and -k. The last axis of an rfft holds |k| already."""
        math = self.calc.math
        others = tuple(j for j in range(len(sizes)) if j != axis)
        marginal = self.calc.array(math.sum(energy, axis=others) if others else energy)
        if axis == len(sizes) - 1:
            return marginal
        return self._folded(marginal, sizes[axis])

    @staticmethod
    def _halved_weights(size: int) -> np.ndarray:
        """The weight of each entry of the last axis of an rfft of `size` points:
        2 for the wavenumbers that stand for k and -k, 1 for 0 and Nyquist."""
        weights = np.full(size // 2 + 1, 2.0)
        weights[0] = 1.0
        if size % 2 == 0:
            weights[-1] = 1.0
        return weights

    @staticmethod
    def _folded(marginal: np.ndarray, size: int) -> np.ndarray:
        """The energy along a full FFT axis summed over k and -k, by |k|."""
        folded = np.zeros(size // 2 + 1)
        np.add.at(folded, np.minimum(np.arange(size), size - np.arange(size)), marginal)
        return folded


@dataclass(frozen=True)
class FourierNames:
    """The features `FourierSpectrum` yields for one side."""

    modes: FourierFeature
    mode_share: FourierFeature
    tail: FourierFeature
    periodic: FourierFeature
    decay: FourierFeature
    regularity: FourierFeature


Spectra = Mapping[SampledFunction, tuple[AxisSpectrum, ...]]


class FourierSpectrum(SidedMeasure[FourierNames]):
    """The energy of each field on a grid per wavenumber along each grid axis
    (`GridSpectra`), and whether the field continues periodically. How fast the
    energy decays is read from the windowed spectra."""

    produces = tuple(FourierFeature)

    SIDES: ClassVar[Mapping[Side, FourierNames]] = {
        Side.INPUTS: FourierNames(
            FourierFeature.INPUTS_MODES,
            FourierFeature.INPUTS_MODE_SHARE,
            FourierFeature.INPUTS_TAIL,
            FourierFeature.INPUTS_PERIODIC,
            FourierFeature.INPUTS_DECAY,
            FourierFeature.INPUTS_REGULARITY,
        ),
        Side.OUTPUTS: FourierNames(
            FourierFeature.OUTPUTS_MODES,
            FourierFeature.OUTPUTS_MODE_SHARE,
            FourierFeature.OUTPUTS_TAIL,
            FourierFeature.OUTPUTS_PERIODIC,
            FourierFeature.OUTPUTS_DECAY,
            FourierFeature.OUTPUTS_REGULARITY,
        ),
    }

    # A field continues periodically if the mean jump across the ends of each grid
    # axis is at most this many mean steps between neighbours.
    JUMP_STEPS: ClassVar[float] = 3.0
    # The fewest points along a grid axis for its ends to be compared.
    PERIODIC_POINTS: ClassVar[int] = 3

    def requirement(self) -> str:
        return (
            "needs a field on a grid of the same size in every sample (meshes and "
            "point clouds are not measured)"
        )

    def fields(
        self, values: SampledValues, side: Side | None = None
    ) -> tuple[SampledFunction, ...]:
        return values.select(side, grid=True)

    def measure_side(
        self,
        values: SampledValues,
        fields: tuple[SampledFunction, ...],
        names: FourierNames,
    ) -> Iterator[Feature]:
        grid = GridSpectra(values.calc)
        spectra = {f: grid.of(f) for f in fields}
        yield self.summarized(
            names.modes, self._most(spectra, lambda s: s.modes(self.LEVEL))
        )
        yield self.summarized(
            names.mode_share,
            self._most(spectra, lambda s: self.share(s.mode_share(self.LEVEL))),
        )
        yield self.summarized(
            names.tail, self._most(spectra, lambda s: self.share(s.tail()))
        )
        yield self._periodic(values.calc, fields, names.periodic)
        yield from self._smoothness({f: grid.of(f, window=True) for f in fields}, names)

    @staticmethod
    def _most(
        spectra: Spectra, read: Callable[[AxisSpectrum], float]
    ) -> dict[SampledFunction, float]:
        """The largest value `read` gives over the grid axes of each function."""
        return {f: max(read(s) for s in each) for f, each in spectra.items()}

    def _periodic(
        self,
        calc: Calculator,
        fields: tuple[SampledFunction, ...],
        name: FourierFeature,
    ) -> Feature:
        """Whether every field continues periodically along every grid axis."""
        open_ = [f for f in fields if not self._continues(calc, f)]
        return self.feature(
            name,
            not open_,
            (
                f"jumps across the grid's ends: {self.named(open_)}"
                if open_
                else "continuous across the ends of every grid axis"
            ),
        )

    def _continues(self, calc: Calculator, function: SampledFunction) -> bool:
        """Whether the jump across the ends of every grid axis with
        `PERIODIC_POINTS` or more points is at most `JUMP_STEPS` mean steps between
        neighbours."""
        math = calc.math
        x = function.stacked
        for axis in function.grid_axes:
            if x.shape[axis] < self.PERIODIC_POINTS:
                continue
            before = (slice(None),) * axis
            jump = calc.number(math.mean(math.abs(x[before + (0,)] - x[before + (-1,)])))
            step = calc.number(math.mean(math.abs(math.diff(x, 1, axis))))
            if jump > self.JUMP_STEPS * step:
                return False
        return True

    def _smoothness(self, windowed: Spectra, names: FourierNames) -> Iterator[Feature]:
        """The slowest decay of the windowed spectra of each field, and the
        roughest regularity it means."""
        decays = {
            f: min((p for p in (s.decay() for s in each) if p is not None), default=None)
            for f, each in windowed.items()
        }
        found = {f: self.rounded(p) for f, p in decays.items() if p is not None}
        if found:
            yield self.summarized(names.decay, found, pick=min)
        kinds = {f: Regularity.of(p) for f, p in decays.items()}
        yield self.feature(
            names.regularity,
            Regularity.roughest(kinds.values()),
            self.each({f: kind.value for f, kind in kinds.items()}),
        )
