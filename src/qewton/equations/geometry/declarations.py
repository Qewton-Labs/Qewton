"""Declarations about sets that a problem makes: `Partition`, parts that fill a whole,
and `Periodic`, two sets that are the same place moved by an offset."""

from __future__ import annotations

from dataclasses import dataclass

from qewton.config.variables import Variable
from qewton.equations.geometry.coordinates import check_coordinate, value_shape
from qewton.equations.geometry.sets import Part, SetNode, check_set
from qewton.equations.printable import Printable
from qewton.equations.scalars import is_real


@dataclass(frozen=True)
class Partition(Printable):
    """Declares that `parts` (a sequence of `Part`s) cover `whole` without overlap;
    `validate` checks it against the problem."""

    whole: SetNode
    parts: tuple[Part, ...]

    def __post_init__(self):
        check_set(self.whole)
        object.__setattr__(self, "parts", tuple(self.parts))
        for part in self.parts:
            if not isinstance(part, Part):
                raise TypeError(f"A partition consists of parts, got {part!r}.")


@dataclass(frozen=True)
class Periodic(Printable):
    """Declares that `second` is `first` moved by `offset` along `axis`.

    Use it for periodic boundary conditions: the two sets are the same place, so the
    functions agree there. For a box [0, L] x [0, H] with Gamma_L at x_1 = 0 and
    Gamma_R at x_1 = L, Periodic(Gamma_L, Gamma_R, x, (L, 0)) says
    Gamma_R = Gamma_L + (L, 0).
    It declares geometry only; the condition on the functions is a separate
    constraint, written with `shift`. `offset` is a number for a one-dimensional axis
    and a tuple of numbers otherwise, as a value of `axis` is.
    """

    first: SetNode
    second: SetNode
    axis: Variable
    offset: float | tuple[float, ...]

    def __post_init__(self):
        self._check_sets()
        object.__setattr__(self, "offset", self._checked_offset())

    def _check_sets(self) -> None:
        check_set(self.first)
        check_set(self.second)
        check_coordinate(self.axis)
        if self.first == self.second:
            raise ValueError("A set cannot be periodic with itself.")
        if (
            self.first.coordinates != self.second.coordinates
            or self.first.codim != self.second.codim
        ):
            raise ValueError("Periodic sets must live in the same coordinates and codim.")
        if self.axis not in self.first.coordinates:
            raise ValueError(
                f"The axis {self.axis.name!r} is not a coordinate of the sets."
            )

    def matches(self, offset: object) -> bool:
        """Whether a shift by `offset` along `axis` moves one of the sets onto the
        other: the declared offset, or its negative."""
        declared = self.offset
        negated = (
            tuple(-v for v in declared) if isinstance(declared, tuple) else -declared
        )
        return offset in (declared, negated)

    def _checked_offset(self) -> float | tuple[float, ...]:
        """The offset, a list turned into a tuple; raises if it is no value of the
        axis or zero."""
        offset = (
            tuple(self.offset) if isinstance(self.offset, (list, tuple)) else self.offset
        )
        values = offset if isinstance(offset, tuple) else (offset,)
        if not all(is_real(v) for v in values):
            raise TypeError(f"The offset must be numbers, got {self.offset!r}.")
        expected = value_shape(self.axis.dim)
        given = (len(offset),) if isinstance(offset, tuple) else ()
        if given != expected:
            needed = f"{expected[0]} numbers" if expected else "a number"
            raise ValueError(
                f"The offset along {self.axis.name!r} needs {needed}, got "
                f"{self.offset!r}."
            )
        if not any(values):
            raise ValueError("The offset must not be zero.")
        return offset
