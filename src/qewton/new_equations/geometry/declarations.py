"""Declarations about sets that a problem makes: `Partition`, parts that fill a whole
without overlap, and `Periodic`, two sets that are the same place moved by an
offset."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from qewton.config.variables import Variable
from qewton.new_equations.geometry.coordinates import check_coordinate, coordinate_value
from qewton.new_equations.geometry.sets import Part, SetNode, check_set, with_factors


@dataclass(frozen=True)
class Partition:
    """Declares that `parts` cover `whole` without overlap, e.g. the subdomains of a
    domain or the parts of its boundary.

    Args:
        whole: The set that is divided.
        parts: The parts it is divided into, each a `Part` of `whole`.

    Attributes:
        whole (SetNode): The set that is divided.
        parts (tuple of Part): The parts.

    Raises:
        TypeError: For an entry that is no part.
        ValueError: Without parts, for a part of another set, or a repeated part.
    """

    whole: SetNode
    parts: tuple[Part, ...]

    def __post_init__(self):
        check_set(self.whole)
        object.__setattr__(self, "parts", tuple(self.parts))
        for part in self.parts:
            if not isinstance(part, Part):
                raise TypeError(f"A partition consists of parts, got {part!r}.")
            if part.of != self.whole:
                raise ValueError(f"{part} is a part of {part.of}, not of {self.whole}.")
        if not self.parts:
            raise ValueError(f"The partition of {self.whole} needs parts.")
        if len(set(self.parts)) != len(self.parts):
            raise ValueError(f"The partition of {self.whole} repeats a part.")

    @classmethod
    def of_markers(cls, sets: Iterable[SetNode]) -> tuple[Partition, ...]:
        """The partitions the mesh markers among `sets` declare: for each part made
        from or named like a marker, the parts of all markers of its whole, if they
        cover it.

        Args:
            sets: Sets, e.g. those a problem uses; products count with their factors.

        Returns:
            tuple of Partition: One per whole, in order of first appearance.
        """
        found: dict[SetNode, Partition] = {}
        for node in with_factors(sets):
            if not isinstance(node, Part) or node.of in found:
                continue
            if node.resolved_marker_id is None:
                continue
            parts = node.of.marked_parts()
            if node.of.covered_by_markers({p.marker_id for p in parts}):  # type: ignore
                found[node.of] = cls(node.of, parts)
        return tuple(found.values())

    def __str__(self) -> str:
        return f"{self.whole} = {' ⊔ '.join(str(part) for part in self.parts)}"


@dataclass(frozen=True)
class Periodic:
    """Declares that `second` is `first` moved by `offset` along `axis`, the geometry
    of a periodic condition; the condition on the functions is a constraint of its
    own, written with `shift`.

    For a box [0, L] × [0, H] with Gamma_L at x₁ = 0 and Gamma_R at x₁ = L,
    `Periodic(Gamma_L, Gamma_R, x, (L, 0))` says Gamma_R = Gamma_L + (L, 0).

    Args:
        first: One of the sets.
        second: The other set, `first` moved by `offset`.
        axis: The coordinate the offset is along.
        offset: A number for a one-dimensional axis, else a tuple of numbers.

    Attributes:
        first (SetNode): One of the sets.
        second (SetNode): The other set.
        axis (Variable): The coordinate of the offset.
        offset (float or tuple of float): The offset.

    Raises:
        TypeError: For an offset that is not made of numbers.
        ValueError: For equal sets, sets in different coordinates, an axis the
            sets do not live in, or an offset of the wrong length or zero.
    """

    first: SetNode
    second: SetNode
    axis: Variable
    offset: float | tuple[float, ...]

    def __post_init__(self):
        self._check_sets()
        offset = coordinate_value(self.axis, self.offset)
        if not any(offset if isinstance(offset, tuple) else (offset,)):
            raise ValueError("The offset must not be zero.")
        object.__setattr__(self, "offset", offset)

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
            raise ValueError("Periodic sets must have the same coordinates and codim.")
        if self.axis not in self.first.coordinates:
            raise ValueError(f"{self.axis.name!r} is no coordinate of the sets.")

    def matches(self, offset: float | tuple[float, ...]) -> bool:
        """Whether a shift by `offset` along `axis` moves one set onto the other.

        Args:
            offset: The offset of a shift.

        Returns:
            bool: True for the declared offset or its negative.
        """
        declared = self.offset
        if isinstance(declared, tuple):
            return offset in (declared, tuple(-v for v in declared))
        return offset in (declared, -declared)

    def __str__(self) -> str:
        offset = self.offset
        if isinstance(offset, tuple):
            text = f"({', '.join(f'{v:g}' for v in offset)})"
        else:
            text = f"{offset:g}"
        return f"{self.second} = {self.first} + {text} along {self.axis.name}"
