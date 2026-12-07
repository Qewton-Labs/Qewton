"""SidedMeasure: a measure of the inputs and of the outputs of a task, each apart.

A subclass names the features it yields for each side in `SIDES`, selects the
functions of a side it reads in `fields`, says in `requirement` what they need, and
implements `measure_side`:

    @dataclass(frozen=True)
    class ExtremeNames:
        largest: ExtremeFeature

    class Extremes(SidedMeasure[ExtremeNames]):
        produces = tuple(ExtremeFeature)
        SIDES = {
            Side.INPUTS: ExtremeNames(ExtremeFeature.INPUTS_LARGEST),
            Side.OUTPUTS: ExtremeNames(ExtremeFeature.OUTPUTS_LARGEST),
        }

        def requirement(self):
            return "needs finite values"

        def fields(self, values, side=None):
            return values.select(side)

        def measure_side(self, values, fields, names):
            calc = values.calc
            largest = {f: calc.number(calc.math.amax(f.flat)) for f in fields}
            yield self.summarized(names.largest, largest)
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, ClassVar, Generic, TypeVar

from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.measures.compute import Calculator
from qewton.fingerprint.measures.measure import Measure
from qewton.fingerprint.measures.values import SampledFunction, SampledValues, Side

Names = TypeVar("Names")


class SidedMeasure(Measure, Generic[Names], register=False):
    """Runs once on the inputs and once on the outputs: on the functions of a side
    that `fields` selects, yielding the features `SIDES` names for it. A side
    without such functions yields nothing; the measure is skipped if neither has
    one."""

    SIDES: ClassVar[Mapping[Side, Any]] = {}
    # The share of the variance or energy that a count of modes covers.
    LEVEL: ClassVar[float] = 0.99

    def requirement(self) -> str:
        """What a function needs for this measure to read it."""
        raise NotImplementedError

    def fields(
        self, values: SampledValues, side: Side | None = None
    ) -> tuple[SampledFunction, ...]:
        """The functions of `values` on `side` (both if None) this measure reads."""
        raise NotImplementedError

    def measure_side(
        self,
        values: SampledValues,
        fields: tuple[SampledFunction, ...],
        names: Names,
    ) -> Iterator[Feature]:
        """Yield the features `names` of one side, read from its `fields`."""
        raise NotImplementedError

    def skip(self, values: SampledValues) -> str | None:
        return None if self.fields(values) else self.requirement()

    def measure(self, values: SampledValues) -> Iterator[Feature]:
        for side, names in self.SIDES.items():
            fields = self.fields(values, side)
            if fields:
                yield from self.measure_side(values, fields, names)

    @classmethod
    def pod_modes(cls, calc: Calculator, function: SampledFunction) -> int:
        """The principal components the drawn samples of `function` need for
        `LEVEL` of their variance."""
        return calc.needed(calc.pod_shares(function.stacked), cls.LEVEL)
