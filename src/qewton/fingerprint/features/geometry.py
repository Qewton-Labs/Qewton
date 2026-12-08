"""GeometryFeatures: the sets the functions live on, and their geometries."""

from __future__ import annotations

from collections.abc import Iterator
from math import prod

from qewton.equations import Boundary, Domain, Interface, Part, PointLayout, Task
from qewton.fingerprint.features.domains import DomainKind
from qewton.fingerprint.features.extractor import FeatureExtractor
from qewton.fingerprint.features.feature import Feature
from qewton.fingerprint.features.names import GeometryFeature
from qewton.fingerprint.features.source import FingerprintSource


class GeometryFeatures(FeatureExtractor):
    """Dimension, parts and geometries of the spatial sets.

    Domains in the time coordinate are left out (see `Task.spatial_domains`). A task
    without sets (data without equations or `on`) has no domains, but still the
    dimension of its coordinates. `domain_kinds` holds a `DomainKind` per spatial
    domain.
    """

    produces = tuple(GeometryFeature)

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        task = source.task
        spatial = task.problem.spatial_coordinates()
        yield self.feature(
            GeometryFeature.DIM,
            sum(c.dim for c in spatial),
            self.listed(f"{c.name}: {c.dim}" for c in spatial),
        )
        yield from self._parts(task)
        yield from self._domains(task)
        moving = [s for s in task.sets if task.varies(s)]
        yield self.feature(
            GeometryFeature.VARIES,
            bool(moving),
            f"varies: {self.listed(moving)}" if moving else "every set is fixed",
        )

    def _parts(self, task: Task) -> Iterator[Feature]:
        """The spatial domains, the named parts of boundaries and domains, the
        interfaces and the periodic identifications."""
        domains = task.spatial_domains
        yield self.feature(GeometryFeature.DOMAINS, len(domains), self.listed(domains))
        sets = task.sets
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
        periodic = task.problem.periodic
        yield self.feature(
            GeometryFeature.PERIODIC,
            bool(periodic),
            f"{len(periodic)} periodic identifications",
        )

    def _domains(self, task: Task) -> Iterator[Feature]:
        """How each spatial domain is given, and the most points of a discrete one."""
        domains = task.spatial_domains
        kinds = {str(d): DomainKind.of(d, task) for d in domains}
        yield self.feature(
            GeometryFeature.DOMAIN_KINDS,
            set(kinds.values()),
            "; ".join(f"{name}: {kind.value}" for name, kind in kinds.items()),
        )
        points = {
            str(d): prod(layout.shape)
            for d in domains
            if (layout := PointLayout.of(d, task)) is not None
        }
        if points:
            yield self.feature(
                GeometryFeature.POINTS_MAX,
                max(points.values()),
                "; ".join(f"{name}: {n}" for name, n in points.items()),
            )
