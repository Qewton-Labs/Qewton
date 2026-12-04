"""GeometryFeatures: the sets the functions live on, and their geometries."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from enum import Enum
from math import prod

from qewton.equations.model.layout import PointLayout
from qewton.equations.geometry.sets import Boundary, Domain, Interface, Part
from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import GeometryFeature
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
        cls, domain: Domain, meshes: Mapping[object, object] | None = None
    ) -> DomainKind:
        """The kind of `domain`, from the geometry a task's `meshes` give it, or
        else the one it was made from."""
        given = (meshes or {}).get(domain)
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

    produces = tuple(GeometryFeature)

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        problem = source.task.problem
        time = problem.time
        spatial = [c for c in problem.coordinates() if c != time]
        yield self.feature(
            GeometryFeature.DIM,
            sum(c.dim for c in spatial),
            self.listed(f"{c.name}: {c.dim}" for c in spatial),
        )
        sets = source.sets
        domains = sorted(
            (s for s in sets if isinstance(s, Domain) and s.ambient != time), key=str
        )
        yield self.feature(GeometryFeature.DOMAINS, len(domains), self.listed(domains))
        boundary = [s for s in sets if isinstance(s, Part) and isinstance(s.of, Boundary)]
        yield self.feature(
            GeometryFeature.BOUNDARY_PARTS, len(boundary), self.listed(boundary)
        )
        inner = [s for s in sets if isinstance(s, Part) and isinstance(s.of, Domain)]
        yield self.feature(GeometryFeature.SUBDOMAINS, len(inner), self.listed(inner))
        interfaces = [s for s in sets if isinstance(s, Interface)]
        yield self.feature(
            GeometryFeature.INTERFACES, len(interfaces), self.listed(interfaces)
        )
        yield self.feature(
            GeometryFeature.PERIODIC,
            bool(problem.periodic),
            f"{len(problem.periodic)} periodic identifications",
        )
        kinds = {str(d): DomainKind.of(d, source.task.meshes) for d in domains}
        yield self.feature(
            GeometryFeature.DISCRETIZATIONS,
            set(kinds.values()),
            "; ".join(f"{name}: {kind.value}" for name, kind in kinds.items()),
        )
        points = {
            str(d): prod(layout.shape)
            for d in domains
            if (layout := PointLayout.of(d, source.task.meshes)) is not None
        }
        if points:
            yield self.feature(
                GeometryFeature.POINTS_MAX,
                max(points.values()),
                "; ".join(f"{name}: {n}" for name, n in points.items()),
            )
        moving = [s for s in sets if source.task.varies(s)]
        yield self.feature(
            GeometryFeature.VARIES,
            bool(moving),
            f"varies: {self.listed(moving)}" if moving else "every set is fixed",
        )
