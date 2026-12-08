"""SidedMeasure: a measure of the inputs and of the outputs of a task, each apart.

A subclass names the features it yields for each side in `SIDES`, declares what it
needs of a function it reads (`NEEDS`, `LEAST`), and implements `measure_side`:

    @dataclass(frozen=True)
    class ExtremeNames:
        largest: ExtremeFeature

    class Extremes(SidedMeasure[ExtremeNames]):
        produces = tuple(ExtremeFeature)
        SIDES = {
            Side.INPUTS: ExtremeNames(ExtremeFeature.INPUTS_LARGEST),
            Side.OUTPUTS: ExtremeNames(ExtremeFeature.OUTPUTS_LARGEST),
        }
        NEEDS = (SampleNeed.FIELD,)

        def measure_side(self, values, functions, names):
            calc = values.calc
            largest = {f: calc.number(calc.math.amax(f.flat)) for f in functions}
            yield self.summarized(names.largest, largest)
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, ClassVar, Generic, TypeVar

from qewton.fingerprint.features import Feature
from qewton.fingerprint.measures.measure import Measure
from qewton.fingerprint.measures.values import SampledFunction, SampledValues, Side

Names = TypeVar("Names")


class SidedMeasure(Measure, Generic[Names], register=False):
    """Runs once on the inputs and once on the outputs: on the functions of a side
    that meet the `requirement`, yielding the features `SIDES` names for it. The
    other functions of a side are listed in `skipped`, so a side without such
    functions yields nothing but its reasons; the measure is skipped if neither side
    has one."""

    SIDES: ClassVar[Mapping[Side, Any]] = {}
    # The share of the variance or energy that a count of modes covers.
    LEVEL: ClassVar[float] = 0.99

    def functions(
        self, values: SampledValues, side: Side | None = None
    ) -> tuple[SampledFunction, ...]:
        """The functions of `values` on `side` (both if None) this measure reads."""
        return values.select(self.requirement, side)

    def measure_side(
        self,
        values: SampledValues,
        functions: tuple[SampledFunction, ...],
        names: Names,
    ) -> Iterator[Feature]:
        """Yield the features `names` of one side, read from its `functions`."""
        raise NotImplementedError

    def skip(self, values: SampledValues) -> str | None:
        if self.functions(values):
            return None
        return self.requirement.reason(values.functions)

    def measure(self, values: SampledValues) -> Iterator[Feature]:
        for side, names in self.SIDES.items():
            self.skipped += self.requirement.shortfalls(values.side(side))
            functions = self.functions(values, side)
            if functions:
                yield from self.measure_side(values, functions, names)
