"""`Measure`: the registered family of extractors that read the drawn values of the
array data of a task; `SidedMeasure`, a measure of the inputs and of the outputs
apart.

A measure runs only in a measurement (`Measurement`), on the samples it drew:

    class Extremes(Measure):
        produces = (ExtremeFeature.LARGEST,)
        NEEDS = (SampleNeed.FIELD,)

        def measure(self, values):
            read = values.select(self.requirement)
            self.skipped += self.requirement.shortfalls(values.functions)
            largest = max(values.calc.number(values.calc.math.amax(f.flat)) for f in read)
            yield ExtremeFeature.LARGEST.feature(largest)

Defining the class registers it in `Measure.registry`, apart from the extractors that
read the task, so a fingerprint reads values only when a measurement is asked for.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import ClassVar

from qewton.problems.equations import Task
from qewton.problems.fingerprint.extractors import Side
from qewton.problems.fingerprint.features import Extractor, Feature, FeatureName
from qewton.problems.fingerprint.measures.requirement import (
    Requirement,
    SampleNeed,
    Skipped,
)
from qewton.problems.fingerprint.measures.values import SampledFunction, SampledValues

Found = Mapping[SampledFunction, float]


class Measure(Extractor):
    """Reads features from the drawn values of the array data of a task.

    Args:
        values: The drawn values.

    Attributes:
        values (SampledValues): The drawn values.
        skipped (list of Skipped): The functions it did not read in its run, and
            why.
        requirement (Requirement): What a function needs for it to read it:
            `NEEDS` and `LEAST`.

    Notes:
        Subclasses set `produces`, `NEEDS` and `LEAST`, implement `measure`, may
        override `skip`, and add to `skipped` the functions they do not read.
    """

    registry: ClassVar[dict[str, type[Extractor]]] = {}

    # The significant digits of a measured value, and the decimals of a share.
    DIGITS: ClassVar[int] = 4
    # What the measure needs of a function it reads, beyond finite values.
    NEEDS: ClassVar[tuple[SampleNeed, ...]] = ()
    # The fewest drawn samples of a function the measure reads.
    LEAST: ClassVar[int] = 1

    def __init__(self, values: SampledValues):
        self.values = values
        self.skipped: list[Skipped] = []

    @property
    def requirement(self) -> Requirement:
        return Requirement(self.NEEDS, self.LEAST)

    # pylint: disable-next=unused-argument
    def skip(self, values: SampledValues) -> str | None:
        """Why the measure cannot run on the drawn values at all.

        Args:
            values: The drawn values.

        Returns:
            str or None: The reason; None if it can run.
        """
        return None

    @abstractmethod
    def measure(self, values: SampledValues) -> Iterator[Feature]:
        """The features of the drawn values; called only if `skip` gives None.

        Args:
            values: The drawn values.

        Yields:
            Feature: One per fact.
        """

    def extract(self, task: Task) -> Iterator[Feature]:
        yield from self.measure(self.values)

    @classmethod
    def rounded(cls, value: float) -> float:
        """A measured value to `DIGITS` significant digits."""
        return float(f"{value:.{cls.DIGITS}g}")

    @classmethod
    def share(cls, value: float) -> float:
        """A share or score to `DIGITS` decimals."""
        return round(float(value), cls.DIGITS) + 0.0

    @staticmethod
    def named(functions: Iterable[SampledFunction]) -> str:
        """The names of sampled functions, comma-separated."""
        return ", ".join(f.name for f in functions)

    @staticmethod
    def each(found: Mapping[SampledFunction, object]) -> str:
        """Each sampled function with its value, e.g. "u: 3; f: 4"."""
        return "; ".join(f"{f.name}: {value}" for f, value in found.items())

    def summarized(
        self,
        name: FeatureName,
        found: Found,
        pick: Callable[[Iterable[float]], float] = max,
        shown: Mapping[SampledFunction, object] | None = None,
    ) -> Feature:
        """A feature of the values found per function.

        Args:
            name: The name of the feature.
            found: The value of each function.
            pick: Picks the value of the feature from them.
            shown: The text of each function in the reason; its value if None.

        Returns:
            Feature: The picked value, with each function's text as the reason.
        """
        return name.feature(pick(found.values()), self.each(shown or found))


class SidedMeasure(Measure, register=False):
    """A measure of the inputs and of the outputs apart: it runs once per side on
    the functions that meet its `requirement`, and lists the others in `skipped`.
    It is skipped if neither side has such a function.

    Notes:
        Subclasses produce the members of one `FeatureName` enum named
        `INPUTS_<name>` and `OUTPUTS_<name>`, and implement `measure_side`, which
        finds the names of its side by `name`.
    """

    # The share of the variance or energy a count of modes covers.
    LEVEL: ClassVar[float] = 0.99

    def name(self, side: Side, short: str) -> FeatureName:
        """The feature of a side, e.g. `PodFeature.OUTPUTS_MODES` for "MODES".

        Args:
            side: The side.
            short: The name without the side.

        Returns:
            FeatureName: The member of `produces` of that name.
        """
        return next(n for n in self.produces if n.name == f"{side.name}_{short}")

    def functions(
        self, values: SampledValues, side: Side | None = None
    ) -> tuple[SampledFunction, ...]:
        """The functions of a side this measure reads.

        Args:
            values: The drawn values.
            side: The side; both if None.

        Returns:
            tuple of SampledFunction: Those that meet the requirement.
        """
        return values.select(self.requirement, side)

    @abstractmethod
    def measure_side(
        self, values: SampledValues, functions: tuple[SampledFunction, ...], side: Side
    ) -> Iterator[Feature]:
        """The features of one side.

        Args:
            values: The drawn values.
            functions: The functions of the side it reads.
            side: The side.

        Yields:
            Feature: The features of the side.
        """

    def skip(self, values: SampledValues) -> str | None:
        if self.functions(values):
            return None
        return self.requirement.reason(values.functions)

    def measure(self, values: SampledValues) -> Iterator[Feature]:
        for side in Side:
            self.skipped += self.requirement.shortfalls(values.side(side))
            functions = self.functions(values, side)
            if functions:
                yield from self.measure_side(values, functions, side)
