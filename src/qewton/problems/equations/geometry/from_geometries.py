"""Sets made from the geometries of `qewton.geometries`.

`domain(geometry)` gives the set of a geometry, named like it (see `geometry_name`);
`boundary_parts(Omega)`
and `subdomains(Omega)` give the parts the markers of its mesh name, each carrying
its marker id. A problem that uses such parts knows the partition they form (see
`Partition.of_markers`).
"""

from __future__ import annotations

from qewton.geometries import Geometry, ProductGeometry
from qewton.problems.equations.geometry.sets import (
    Boundary,
    Domain,
    Part,
    Product,
    SetNode,
)


def geometry_name(geometry: Geometry) -> str:
    """The name of a geometry in sets and messages: the one given, else its class
    name.

    Args:
        geometry: A geometry of `qewton.geometries`.

    Returns:
        str: The name.
    """
    return geometry.name or type(geometry).__name__


def domain(geometry: Geometry, name: str | None = None) -> SetNode:
    """The set of a geometry.

    Args:
        geometry: A geometry of `qewton.geometries`, continuous or discrete.
        name: The name of the domain; by default that of the geometry (see
            `geometry_name`).

    Returns:
        SetNode: A `Domain` carrying the geometry; for a product geometry the
            product of the domains of its factors, each named like its factor.

    Raises:
        TypeError: For anything that is no geometry.
        ValueError: For a name given to a product geometry.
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
    return Domain(name or geometry_name(geometry), geometry=geometry)


def boundary_parts(of: Domain) -> tuple[Part, ...]:
    """The parts of the boundary of `of` that the facet markers of its mesh name.

    Args:
        of: A domain made from a marked mesh.

    Returns:
        tuple of Part: One `Part` of `Boundary(of)` per marker, carrying its id.

    Raises:
        ValueError: If the geometry of `of` has no boundary markers.
    """
    found = Boundary(of).marked_parts()
    if not found:
        raise ValueError(
            f"{of} has no boundary markers; make it from a marked mesh with "
            "domain(mesh)."
        )
    return found


def subdomains(of: Domain) -> tuple[Part, ...]:
    """The subdomains of `of` that the cell markers of its mesh name.

    Args:
        of: A domain made from a marked mesh.

    Returns:
        tuple of Part: One `Part` of `of` per marker, carrying its id.

    Raises:
        ValueError: If the geometry of `of` has no cell markers.
    """
    found = of.marked_parts()
    if not found:
        raise ValueError(
            f"{of} has no subdomain markers; make it from a marked mesh with "
            "domain(mesh)."
        )
    return found
