"""The sets of geometries.

`domain(geometry)` gives the set of a geometry, named like it; `boundary_parts(Omega)`
and `subdomains(Omega)` give the parts its mesh markers name, each carrying its
marker id, and a problem that uses them knows the partition they form
(`marker_partitions`).
"""

from __future__ import annotations

from collections.abc import Iterable

from qewton.equations.geometry.declarations import Partition
from qewton.equations.geometry.sets import (
    Boundary,
    Domain,
    Part,
    Product,
    SetNode,
    parts_among,
    with_factors,
)
from qewton.geometries import Geometry, ProductGeometry


def domain(geometry: Geometry, name: str | None = None) -> SetNode:
    """The set of a geometry, named `name`, else like the geometry, else like its class.

    A product geometry gives the product of the domains of its factors, each named
    like its factor; it takes no name of its own.
    """
    if isinstance(geometry, ProductGeometry):
        if name is not None:
            raise ValueError(
                "A product has no name of its own; name its factors instead, e.g. "
                "square.named('Omega') * interval.named('I')."
            )
        return Product(tuple(domain(factor) for factor in geometry.factors))
    if not isinstance(geometry, Geometry):
        raise TypeError(f"Expected a geometry, got {type(geometry).__name__}.")
    return Domain(name or geometry.name or type(geometry).__name__, geometry=geometry)


def _meshed(of: SetNode) -> Domain:
    """`of` if it is a domain with a geometry; raises ValueError otherwise."""
    meshed = of.domain_with_geometry
    if meshed is None or meshed is not of:
        raise ValueError(
            f"{of} has no geometry, so it has no markers; make it from a mesh "
            "geometry with domain(geometry)."
        )
    return meshed


def boundary_parts(of: Domain) -> tuple[Part, ...]:
    """The parts of the boundary of `of` that the facet markers of its mesh name,
    each a `Part` of `Boundary(of)` carrying its marker id. Raises ValueError if `of`
    has no geometry or its geometry no facet markers."""
    found = Boundary(_meshed(of)).marked_parts()
    if not found:
        raise ValueError(f"The geometry of {of.name} has no boundary markers.")
    return found


def subdomains(of: Domain) -> tuple[Part, ...]:
    """The subdomains of `of` that the cell markers of its mesh name, each a `Part`
    of `of` carrying its marker id. Raises ValueError if `of` has no geometry or its
    geometry no cell markers."""
    found = _meshed(of).marked_parts()
    if not found:
        raise ValueError(f"The geometry of {of.name} has no subdomain markers.")
    return found


def marker_partitions(sets: Iterable[SetNode]) -> tuple[Partition, ...]:
    """The partitions the markers of the geometries among `sets` declare.

    For each part among `sets` that names a marker, the markers of the same kind
    partition its whole (the boundary, or the domain) if they cover it all.
    """
    found: dict[SetNode, Partition] = {}
    for node in parts_among(with_factors(sets)):
        if node.of in found or node.resolved_marker_id() is None:
            continue
        parts = node.of.marked_parts()
        if node.of.covered_by_markers({p.marker_id for p in parts}):  # type: ignore[misc]
            found[node.of] = Partition(node.of, parts)
    return tuple(found.values())
