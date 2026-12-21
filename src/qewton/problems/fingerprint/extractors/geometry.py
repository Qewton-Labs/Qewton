"""`GeometryFeatures`: the spatial sets of the problem and their geometries, and
`DomainKind`, how a domain is given."""

from __future__ import annotations

from collections.abc import Iterator
from enum import Enum
from math import prod

from qewton.geometries import Structure
from qewton.problems.equations import Domain, Interface, Part, SetNode, Task, with_factors
from qewton.problems.fingerprint.features import (
    Extractor,
    Feature,
    FeatureKind,
    FeatureName,
)


class DomainKind(Enum):
    """How a domain is given: without a geometry, by a continuous one, or by the
    points of a discrete one, by its `Structure`."""

    SYMBOLIC = "symbolic"
    CONTINUOUS = "continuous"
    GRID = "grid"
    MESH = "mesh"
    POINTS = "points"

    @classmethod
    def of(cls, domain: Domain) -> DomainKind:
        """The kind of a domain.

        Args:
            domain: The domain.

        Returns:
            DomainKind: That of the structure of its discrete geometry, else whether
            it was made from a continuous geometry.
        """
        if domain.discrete_geometry is not None:
            return _OF_STRUCTURE[domain.discrete_geometry.structure]
        return cls.SYMBOLIC if domain.geometry is None else cls.CONTINUOUS


# The kind of the domains of each structure of a discrete geometry.
_OF_STRUCTURE = {
    Structure.GRID: DomainKind.GRID,
    Structure.MESH: DomainKind.MESH,
    Structure.POINTS: DomainKind.POINTS,
}


class GeometryFeature(FeatureName):
    """The spatial sets of the problem (`GeometryFeatures`). Sets in time, such as a
    time interval, are left out; a task without sets has only its dimension."""

    DIM = (
        "geometry.dim",
        FeatureKind.INT,
        "The spatial dimension: the components of the coordinates other than time.",
    )
    DOMAINS = "geometry.domains", FeatureKind.INT, "The number of spatial domains."
    DOMAIN_KINDS = (
        "geometry.domain_kinds",
        FeatureKind.CATEGORIES,
        "How the spatial domains are given.",
        DomainKind,
    )
    POINTS_MAX = (
        "geometry.points_max",
        FeatureKind.INT,
        "The most points of a discrete domain; absent without one.",
    )
    BOUNDARY_PARTS = (
        "geometry.boundary_parts",
        FeatureKind.INT,
        "The number of named parts of boundaries.",
    )
    SUBDOMAINS = (
        "geometry.subdomains",
        FeatureKind.INT,
        "The number of named parts of domains.",
    )
    INTERFACES = (
        "geometry.interfaces",
        FeatureKind.INT,
        "The number of interfaces between subdomains.",
    )
    PERIODIC = (
        "geometry.periodic",
        FeatureKind.BOOL,
        "Whether two parts of a boundary are identified as periodic.",
    )


class GeometryFeatures(Extractor):
    """The dimension, domains and parts of the spatial sets."""

    produces = tuple(GeometryFeature)

    def extract(self, task: Task) -> Iterator[Feature]:
        problem = task.problem
        spatial = sorted(
            (c for c in problem.coordinates() if c != problem.time), key=lambda c: c.name
        )
        yield GeometryFeature.DIM.feature(
            sum(c.dim for c in spatial), ", ".join(f"{c.name}: {c.dim}" for c in spatial)
        )
        sets = [
            s for s in with_factors(problem.sets()) if problem.time not in s.coordinates
        ]
        yield from self._domains([s for s in sets if isinstance(s, Domain)])
        parts = [s for s in sets if isinstance(s, Part)]
        for name, found in (
            (GeometryFeature.BOUNDARY_PARTS, [p for p in parts if p.on_boundary]),
            (GeometryFeature.SUBDOMAINS, [p for p in parts if not p.on_boundary]),
            (GeometryFeature.INTERFACES, [s for s in sets if isinstance(s, Interface)]),
        ):
            yield name.feature(len(found), listed(found))
        periodic = [f"{p.first} ~ {p.second}" for p in problem.periodic]
        yield GeometryFeature.PERIODIC.feature(bool(periodic), ", ".join(periodic))

    def _domains(self, domains: list[Domain]) -> Iterator[Feature]:
        # The domains, how each is given, and the most points of a discrete one.
        yield GeometryFeature.DOMAINS.feature(len(domains), listed(domains))
        kinds = {domain: DomainKind.of(domain) for domain in domains}
        yield GeometryFeature.DOMAIN_KINDS.feature(
            set(kinds.values()), "; ".join(f"{d}: {k.value}" for d, k in kinds.items())
        )
        points = {
            domain: prod(domain.discrete_geometry.shape)
            for domain in domains
            if domain.discrete_geometry is not None
        }
        if points:
            yield GeometryFeature.POINTS_MAX.feature(
                max(points.values()), "; ".join(f"{d}: {n}" for d, n in points.items())
            )


def listed(sets: list[SetNode]) -> str:
    """Sets as reasons list them.

    Args:
        sets: The sets.

    Returns:
        str: Their names in order, comma-separated.
    """
    return ", ".join(map(str, sets))
