"""DomainKind: how a spatial domain of a task is given, a value of the category
feature `geometry.domain_kinds`."""

from __future__ import annotations

from enum import Enum

from qewton.equations import Domain, Task
from qewton.geometries import Structure


class DomainKind(Enum):
    """How a domain is given: without a geometry, by a continuous one, or by the
    points of a discrete one. `structure` is the `Structure` of the discrete
    geometries of the kind, None for the kinds without one."""

    structure: Structure | None

    SYMBOLIC = "symbolic", None
    CONTINUOUS = "continuous", None
    GRID = "grid", Structure.GRID
    MESH = "mesh", Structure.MESH
    POINTS = "points", Structure.POINTS

    def __new__(cls, value: str, structure: Structure | None):
        member = object.__new__(cls)
        member._value_ = value
        member.structure = structure
        return member

    @classmethod
    def of(cls, domain: Domain, task: Task) -> DomainKind:
        """The kind of `domain` in `task`: that of the structure of its discrete
        geometry (see `Task.geometry_of`), else whether it was made from a continuous
        geometry."""
        discrete = task.geometry_of(domain)
        if discrete is not None:
            return cls.of_structure(discrete.structure)
        return cls.SYMBOLIC if domain.geometry is None else cls.CONTINUOUS

    @classmethod
    def of_structure(cls, structure: Structure) -> DomainKind:
        """The kind of the discrete geometries of `structure`. Raises ValueError for a
        structure no kind declares."""
        for kind in cls:
            if kind.structure is structure:
                return kind
        raise ValueError(
            f"No DomainKind declares the structure {structure}; add a member for it."
        )
