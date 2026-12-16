"""Requirement: what a measure needs of a sampled function to read it.

A measure declares the `SampleNeed`s of the functions it reads in `NEEDS` and the
fewest drawn samples in `LEAST`; its `requirement` combines them. The requirement
selects the functions a measure reads (`SampledValues.select`) and says, as
`Skipped`, why the others are not read:

    class Extremes(Measure):
        NEEDS = (SampleNeed.FIELD, SampleNeed.FIXED)
        LEAST = 2

Every requirement asks for finite values.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qewton.fingerprint.measures.values import SampledFunction


class SampleNeed(Enum):
    """A property a measure may need of a sampled function. Each member says what
    it asks (`asks`) and tests a `SampledFunction` for it (`met_by`)."""

    asks: str
    test: Callable[[SampledFunction], bool]

    FIELD = "field", "values at several points", lambda f: f.field
    FIXED = "fixed", "the same points in every sample", lambda f: f.fixed
    GRID = (
        "grid",
        "a grid of the same size in every sample (meshes and point clouds are not "
        "measured)",
        lambda f: f.grid,
    )
    NEIGHBOURS = (
        "neighbours",
        "two or more points along a grid axis",
        lambda f: any(size > 1 for size in f.grid_shape),
    )
    POSITIONS_KNOWN = (
        "positions_known",
        "points at known positions (a grid or a geometry)",
        lambda f: f.positions_known,
    )

    def __new__(cls, value: str, asks: str, test: Callable[[SampledFunction], bool]):
        member = object.__new__(cls)
        member._value_ = value
        member.asks = asks
        member.test = test
        return member

    def met_by(self, function: SampledFunction) -> bool:
        """Whether `function` has this property."""
        return self.test(function)


@dataclass(frozen=True)
class Skipped:
    """Sampled functions a measure did not read, by `names`, and why."""

    names: str
    reason: str

    def __str__(self) -> str:
        return f"{self.names}: {self.reason}"


@dataclass(frozen=True)
class Requirement:
    """What a sampled function needs for a measure to read it: finite values, every
    one of `needs`, and `least` drawn samples or more."""

    FINITE = "finite values"

    needs: tuple[SampleNeed, ...] = ()
    least: int = 1

    def missing(
        self, function: SampledFunction, count: int | None = None
    ) -> tuple[str, ...]:
        """What `function` lacks of this requirement, as the needs ask it; `count` is
        the number of samples it is read on, by default its drawn samples."""
        count = function.count if count is None else count
        found = [] if function.finite else [self.FINITE]
        found += [need.asks for need in self.needs if not need.met_by(function)]
        if count < self.least:
            found.append(f"{self.least} or more drawn samples ({count} drawn)")
        return tuple(found)

    def met_by(self, function: SampledFunction, count: int | None = None) -> bool:
        """Whether `function`, read on `count` samples (see `missing`), meets this
        requirement."""
        return not self.missing(function, count)

    def shortfalls(
        self, functions: Iterable[SampledFunction], count: int | None = None
    ) -> tuple[Skipped, ...]:
        """The functions among `functions` that do not meet this requirement, read
        on `count` samples (see `missing`), grouped by what they lack."""
        lacking: dict[tuple[str, ...], list[SampledFunction]] = {}
        for function in functions:
            missing = self.missing(function, count)
            if missing:
                lacking.setdefault(missing, []).append(function)
        return tuple(
            Skipped(", ".join(f.name for f in group), "needs " + self.joined(missing))
            for missing, group in lacking.items()
        )

    def reason(
        self, functions: Iterable[SampledFunction], count: int | None = None
    ) -> str | None:
        """Why some of `functions` do not meet this requirement (see `shortfalls`);
        None if every one does."""
        return "; ".join(str(s) for s in self.shortfalls(functions, count)) or None

    @staticmethod
    def joined(parts: Iterable[str]) -> str:
        """`parts` as a list in words: "a, b and c"."""
        items = list(parts)
        if len(items) < 2:
            return "".join(items)
        return f"{', '.join(items[:-1])} and {items[-1]}"
