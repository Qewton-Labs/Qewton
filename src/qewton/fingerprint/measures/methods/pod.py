"""PodSpectrum: the principal components of the fields across the drawn samples."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import prod
from typing import ClassVar

from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import PodFeature
from qewton.fingerprint.measures.methods.sided import SidedMeasure
from qewton.fingerprint.measures.values import SampledFunction, SampledValues, Side


@dataclass(frozen=True)
class PodNames:
    """The features `PodSpectrum` yields for one side."""

    modes: PodFeature
    rank_share: PodFeature
    resolved: PodFeature


class PodSpectrum(SidedMeasure[PodNames]):
    """The principal components of each field with the same points in every sample,
    from the singular values of the Gram matrix of its centered samples (one row
    per sample, so the cost grows with the points only linearly). The rank share
    divides the modes by the most the drawn samples could show (`possible`)."""

    produces = tuple(PodFeature)

    SIDES: ClassVar[Mapping[Side, PodNames]] = {
        Side.INPUTS: PodNames(
            PodFeature.INPUTS_MODES,
            PodFeature.INPUTS_RANK_SHARE,
            PodFeature.INPUTS_RESOLVED,
        ),
        Side.OUTPUTS: PodNames(
            PodFeature.OUTPUTS_MODES,
            PodFeature.OUTPUTS_RANK_SHARE,
            PodFeature.OUTPUTS_RESOLVED,
        ),
    }

    LEAST = 2
    # The fewest drawn samples per mode that resolve the modes.
    SAMPLES_PER_MODE: ClassVar[int] = 2

    def requirement(self) -> str:
        return (
            "needs a field with the same points in every sample and "
            f"{self.LEAST} or more drawn samples"
        )

    def fields(
        self, values: SampledValues, side: Side | None = None
    ) -> tuple[SampledFunction, ...]:
        return values.select(side, fields=True, stacked=True, least=self.LEAST)

    def measure_side(
        self,
        values: SampledValues,
        fields: tuple[SampledFunction, ...],
        names: PodNames,
    ) -> Iterator[Feature]:
        counts = {f: self.pod_modes(values.calc, f) for f in fields}
        yield self.summarized(
            names.modes,
            counts,
            shown={f: f"{n} of {f.count} samples" for f, n in counts.items()},
        )
        yield self.summarized(
            names.rank_share,
            {f: self.share(n / self.possible(f)) for f, n in counts.items()},
            shown={f: f"{n} of {self.possible(f)} modes" for f, n in counts.items()},
        )
        unresolved = [f for f, n in counts.items() if self.SAMPLES_PER_MODE * n > f.count]
        yield self.feature(
            names.resolved,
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
