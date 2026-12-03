"""GeometryFeatures: the sets the functions live on, and their geometries."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from enum import Enum
from math import prod

from qewton.equations.analysis.layouts import PointLayout
from qewton.equations.geometry.sets import Boundary, Domain, Interface, Part
from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.source import FingerprintSource
from qewton.geometries.base import DiscreteGeometry, Geometry


class DomainKind(Enum):
    """How a domain is given: without a geometry, by a continuous one, or by the
    points of a discrete one (see `geometries.base.Structure`)."""

    SYMBOLIC = "symbolic"
    CONTINUOUS = "continuous"
    GRID = "grid"
    MESH = "mesh"
    POINTS = "points"

    @classmethod
    def of(
        cls, domain: Domain, values: Mapping[object, object] | None = None
    ) -> DomainKind:
        """The kind of `domain`, from the geometry a task's `values` give it, or
        else the one it was made from."""
        given = (values or {}).get(domain)
        geometry = given if isinstance(given, Geometry) else domain.geometry
        if geometry is None:
            return cls.SYMBOLIC
        if isinstance(geometry, DiscreteGeometry):
            return cls[geometry.structure.name]
        return cls.CONTINUOUS


class GeometryFeatures(FeatureExtractor):
    """Dimension, parts and geometries of the spatial sets.

    Domains in the time coordinate are left out. A task without sets (data without
    equations or `on`) has no domains, but still the dimension of its coordinates.
    `discretizations` holds a `DomainKind` per spatial domain.
    """

    group = "geometry"
    produces = (
        "dim",
        "domains",
        "boundary_parts",
        "subdomains",
        "interfaces",
        "periodic",
        "discretizations",
        "points.max",
        "varies",
    )

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        problem = source.task.problem
        time = problem.time
        spatial = [c for c in problem.coordinates() if c != time]
        yield self.feature(
            "dim",
            sum(c.dim for c in spatial),
            self.listed(f"{c.name}: {c.dim}" for c in spatial),
        )
        sets = source.sets
        domains = sorted(
            (s for s in sets if isinstance(s, Domain) and s.ambient != time), key=str
        )
        yield self.feature("domains", len(domains), self.listed(domains))
        boundary = [s for s in sets if isinstance(s, Part) and isinstance(s.of, Boundary)]
        yield self.feature("boundary_parts", len(boundary), self.listed(boundary))
        inner = [s for s in sets if isinstance(s, Part) and isinstance(s.of, Domain)]
        yield self.feature("subdomains", len(inner), self.listed(inner))
        interfaces = [s for s in sets if isinstance(s, Interface)]
        yield self.feature("interfaces", len(interfaces), self.listed(interfaces))
        yield self.feature(
            "periodic",
            bool(problem.periodic),
            f"{len(problem.periodic)} periodic identifications",
        )
        kinds = {str(d): DomainKind.of(d, source.task.values) for d in domains}
        yield self.feature(
            "discretizations",
            set(kinds.values()),
            "; ".join(f"{name}: {kind.value}" for name, kind in kinds.items()),
        )
        points = {
            str(d): prod(layout.shape)
            for d in domains
            if (layout := PointLayout.of(d, source.task.values)) is not None
        }
        if points:
            yield self.feature(
                "points.max",
                max(points.values()),
                "; ".join(f"{name}: {n}" for name, n in points.items()),
            )
        moving = [s for s in sets if source.task.varies(s)]
        yield self.feature(
            "varies",
            bool(moving),
            f"varies: {self.listed(moving)}" if moving else "every set is fixed",
        )
