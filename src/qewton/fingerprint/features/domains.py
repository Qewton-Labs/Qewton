"""Values of category features: how a spatial domain of a task is given
(`DomainKind`), and how smooth a sampled field is (`Regularity`)."""

from __future__ import annotations

from collections.abc import Iterable
from math import inf
from enum import Enum

from qewton.equations.geometry import Domain
from qewton.equations.model import Task


class DomainKind(Enum):
    """How a domain is given: without a geometry, by a continuous one, or by the
    points of a discrete one (see `geometries.base.Structure`)."""

    SYMBOLIC = "symbolic"
    CONTINUOUS = "continuous"
    GRID = "grid"
    MESH = "mesh"
    POINTS = "points"

    @classmethod
    def of(cls, domain: Domain, task: Task) -> DomainKind:
        """The kind of `domain` in `task`: the structure of its discrete geometry
        (see `Task.geometry_of`), else whether it was made from a continuous
        geometry."""
        discrete = task.geometry_of(domain)
        if discrete is not None:
            return cls[discrete.structure.name]
        return cls.SYMBOLIC if domain.geometry is None else cls.CONTINUOUS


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
