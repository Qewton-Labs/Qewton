"""FourierSpectrum: the energy per wavenumber of the fields on grids, how fast it
decays, and whether the fields continue periodically.

`GridSpectra` computes an `AxisSpectrum` per grid axis of a field; the spectrum
reads off the modes, the tail and the decay of the energy along its axis.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from math import inf
from typing import ClassVar

import numpy as np

from qewton.fingerprint.features import Feature, FeatureKind, FeatureName
from qewton.fingerprint.measures.compute import Calculator, Spectrum
from qewton.fingerprint.measures.methods.sided import SidedMeasure
from qewton.fingerprint.measures.requirement import SampleNeed
from qewton.fingerprint.measures.values import SampledFunction, SampledValues, Side


@dataclass(frozen=True, eq=False)
class AxisSpectrum(Spectrum):
    """The shares of the energy of a field at the wavenumbers |k| = 0, 1, ..., N // 2
    along one grid axis of N points, averaged over the samples and components;
    empty if the field does not vary. Its modes are the wavenumbers."""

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

    @property
    def wavenumbers(self) -> np.ndarray:
        """The wavenumber |k| of each share."""
        return np.arange(len(self.shares))

    @property
    def highest(self) -> int:
        """The highest wavenumber the grid resolves, N // 2."""
        return len(self.shares) - 1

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
        axes, sizes = function.grid_axes, function.grid_shape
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


class Regularity(Enum):
    """How smooth a field is, from how fast the energy of its Fourier spectrum
    decays with the wavenumber k: as k^-p with p below 1 (rough: noise, or structure
    finer than the grid), below 3 (jumps: E ~ k^-2 for a discontinuity), below 5
    (kinks: E ~ k^-4 for a jump in the first derivative), or faster (smooth). In
    order from the roughest; `below` is the exponent a decay stays under."""

    below: float

    ROUGH = "rough", 1.0
    JUMPS = "jumps", 3.0
    KINKS = "kinks", 5.0
    SMOOTH = "smooth", inf

    def __new__(cls, value: str, below: float):
        member = object.__new__(cls)
        member._value_ = value
        member.below = below
        return member

    @classmethod
    def of(cls, decay: float | None) -> Regularity:
        """The regularity of a decay exponent p; smooth for None, a spectrum that
        falls to round-off before the high wavenumbers."""
        if decay is None:
            return cls.SMOOTH
        return next(kind for kind in cls if decay < kind.below)

    @classmethod
    def roughest(cls, found: Iterable[Regularity]) -> Regularity:
        """The roughest of `found`."""
        order = list(cls)
        return min(found, key=order.index)


class FourierFeature(FeatureName):
    """The Fourier spectrum of the sampled fields on grids (`FourierSpectrum`), with
    the mean of each sample removed; meshes and point clouds are not measured.
    Absent for a side without a field on a grid of the same size in every
    sample.

    The decay and regularity are read from the spectrum of the fields times a
    window that vanishes smoothly at the ends of each grid axis, so they tell how
    smooth a field is inside the grid, whether or not it continues periodically
    (`periodic` tells that)."""

    INPUTS_MODES = (
        "fourier.inputs.modes",
        FeatureKind.INT,
        "The most Fourier modes per grid axis any input field needs for "
        "{extractor.LEVEL:.0%} of its energy; a guide for the modes of an FNO.",
    )
    INPUTS_MODE_SHARE = (
        "fourier.inputs.mode_share",
        FeatureKind.FLOAT,
        "The largest share of the wavenumbers a grid axis resolves (N // 2 + 1 for "
        "N points) that an input field needs for {extractor.LEVEL:.0%} of its "
        "energy; near 0 for a smooth field on a fine grid, the same in any "
        "dimension.",
    )
    INPUTS_TAIL = (
        "fourier.inputs.tail",
        FeatureKind.FLOAT,
        "The largest share of the energy of an input field, over its grid axes, at "
        f"wavenumbers above {AxisSpectrum.TAIL_FROM:g} of the highest the grid "
        "resolves; near 0 for smooth, well resolved fields.",
    )
    INPUTS_PERIODIC = (
        "fourier.inputs.periodic",
        FeatureKind.BOOL,
        "Whether every input field continues periodically along every grid axis: "
        "the jump from its last to its first value is at most "
        "{extractor.JUMP_STEPS:g} times its mean step between neighbours.",
    )
    INPUTS_DECAY = (
        "fourier.inputs.decay",
        FeatureKind.FLOAT,
        "The smallest exponent p of a decay E ~ k^-p of the energy of an input "
        "field along a grid axis, fitted over the wavenumbers from "
        f"{AxisSpectrum.FIT_FROM:g} to {AxisSpectrum.FIT_TO:g} of the highest where "
        f"the energy is above {AxisSpectrum.FLOOR:g} of the total: about 2 for "
        "jumps, 4 for kinks, 0 for noise. Absent if every spectrum falls below "
        "that there (smooth and resolved).",
    )
    INPUTS_REGULARITY = (
        "fourier.inputs.regularity",
        FeatureKind.CATEGORY,
        "How smooth the roughest input field is, from its decay (see "
        "`Regularity`): an FNO or a spectral method suits smooth fields, while "
        "jumps call for local methods or many modes.",
        Regularity,
    )
    OUTPUTS_MODES = (
        "fourier.outputs.modes",
        FeatureKind.INT,
        "The most Fourier modes per grid axis any output field needs for "
        "{extractor.LEVEL:.0%} of its energy.",
    )
    OUTPUTS_MODE_SHARE = (
        "fourier.outputs.mode_share",
        FeatureKind.FLOAT,
        "The largest share of the wavenumbers a grid axis resolves that an output "
        "field needs for {extractor.LEVEL:.0%} of its energy.",
    )
    OUTPUTS_TAIL = (
        "fourier.outputs.tail",
        FeatureKind.FLOAT,
        "The largest share of the energy of an output field, over its grid axes, at "
        f"wavenumbers above {AxisSpectrum.TAIL_FROM:g} of the highest the grid "
        "resolves.",
    )
    OUTPUTS_PERIODIC = (
        "fourier.outputs.periodic",
        FeatureKind.BOOL,
        "Whether every output field continues periodically along every grid axis, "
        "as for the inputs.",
    )
    OUTPUTS_DECAY = (
        "fourier.outputs.decay",
        FeatureKind.FLOAT,
        "The smallest exponent p of a decay E ~ k^-p of the energy of an output "
        "field, as for the inputs.",
    )
    OUTPUTS_REGULARITY = (
        "fourier.outputs.regularity",
        FeatureKind.CATEGORY,
        "How smooth the roughest output field is, from its decay.",
        Regularity,
    )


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

    NEEDS = (SampleNeed.GRID,)

    def measure_side(
        self,
        values: SampledValues,
        functions: tuple[SampledFunction, ...],
        names: FourierNames,
    ) -> Iterator[Feature]:
        grid = GridSpectra(values.calc)
        spectra = {f: grid.of(f) for f in functions}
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
        yield self._periodic(values.calc, functions, names.periodic)
        yield from self._smoothness(
            {f: grid.of(f, window=True) for f in functions}, names
        )

    @staticmethod
    def _most(
        spectra: Spectra, read: Callable[[AxisSpectrum], float]
    ) -> dict[SampledFunction, float]:
        """The largest value `read` gives over the grid axes of each function."""
        return {f: max(read(s) for s in each) for f, each in spectra.items()}

    def _periodic(
        self,
        calc: Calculator,
        functions: tuple[SampledFunction, ...],
        name: FourierFeature,
    ) -> Feature:
        """Whether every field continues periodically along every grid axis."""
        open_ = [f for f in functions if not self._continues(calc, f)]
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
