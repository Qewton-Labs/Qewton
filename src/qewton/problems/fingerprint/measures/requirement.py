"""`Requirement`: what a measure needs of a sampled function to read it.

A measure declares the `SampleNeed`s of the functions it reads in `NEEDS` and the
fewest drawn samples in `LEAST`; its `requirement` combines them, selects the
functions it reads and says, as `Skipped`, why it does not read the others. Every
requirement asks for finite values.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qewton.problems.fingerprint.measures.values import SampledFunction


class SampleNeed(Enum):
    """A property a measure may need of a sampled function: the property of
    `SampledFunction` of the same name.

    Attributes:
        asks (str): What it asks, in words.
    """

    asks: str

    FIELD = "field", "values at several points"
    FIXED = "fixed", "the same points in every sample"
    GRID = (
        "grid",
        "a grid of the same size in every sample (meshes and point clouds are not "
        "measured)",
    )
    NEIGHBOURS = "neighbours", "two or more points along a grid axis"
    POSITIONS_KNOWN = (
        "positions_known",
        "points at known positions (a grid or a geometry)",
    )

    def __new__(cls, value: str, asks: str):
        member = object.__new__(cls)
        member._value_ = value
        member.asks = asks
        return member

    def met_by(self, function: SampledFunction) -> bool:
        """Whether a sampled function has this property.

        Args:
            function: The sampled function.

        Returns:
            bool: Its property of this name.
        """
        return bool(getattr(function, self.value))


@dataclass(frozen=True)
class Skipped:
    """Sampled functions a measure did not read, and why.

    Args:
        names: The names of the functions, comma-separated.
        reason: Why.

    Attributes:
        names (str): The names.
        reason (str): Why.
    """

    names: str
    reason: str

    def __str__(self) -> str:
        return f"{self.names}: {self.reason}"


@dataclass(frozen=True)
class Requirement:
    """What a sampled function needs for a measure to read it: finite values, every
    one of `needs`, and `least` drawn samples or more.

    Args:
        needs: The properties.
        least: The fewest drawn samples.

    Attributes:
        needs (tuple of SampleNeed): The properties.
        least (int): The fewest drawn samples.
    """

    FINITE = "finite values"

    needs: tuple[SampleNeed, ...] = ()
    least: int = 1

    def missing(
        self, function: SampledFunction, count: int | None = None
    ) -> tuple[str, ...]:
        """What a function lacks of this requirement, in words.

        Args:
            function: The sampled function.
            count: The number of samples it is read on; its drawn samples if None.

        Returns:
            tuple of str: What it lacks; empty if it meets the requirement.
        """
        count = function.count if count is None else count
        found = [] if function.finite else [self.FINITE]
        found += [need.asks for need in self.needs if not need.met_by(function)]
        if count < self.least:
            found.append(f"{self.least} or more drawn samples ({count} drawn)")
        return tuple(found)

    def met_by(self, function: SampledFunction, count: int | None = None) -> bool:
        """Whether a function meets this requirement (see `missing`).

        Args:
            function: The sampled function.
            count: The number of samples it is read on.

        Returns:
            bool: Whether it lacks nothing.
        """
        return not self.missing(function, count)

    def shortfalls(
        self, functions: Iterable[SampledFunction], count: int | None = None
    ) -> tuple[Skipped, ...]:
        """The functions that do not meet this requirement, grouped by what they lack.

        Args:
            functions: The sampled functions.
            count: The number of samples they are read on.

        Returns:
            tuple of Skipped: One per group.
        """
        lacking: dict[tuple[str, ...], list[SampledFunction]] = {}
        for function in functions:
            missing = self.missing(function, count)
            if missing:
                lacking.setdefault(missing, []).append(function)
        return tuple(
            Skipped(", ".join(f.name for f in group), "needs " + joined(missing))
            for missing, group in lacking.items()
        )

    def reason(
        self, functions: Iterable[SampledFunction], count: int | None = None
    ) -> str | None:
        """Why some functions do not meet this requirement.

        Args:
            functions: The sampled functions.
            count: The number of samples they are read on.

        Returns:
            str or None: The shortfalls; None if every function meets it.
        """
        return "; ".join(str(s) for s in self.shortfalls(functions, count)) or None


def joined(parts: Iterable[str]) -> str:
    """Parts as a list in words.

    Args:
        parts: The parts.

    Returns:
        str: "a, b and c".
    """
    items = list(parts)
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"
