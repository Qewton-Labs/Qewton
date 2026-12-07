"""`Marker`: a named piece of a meshed geometry.

A mesh names pieces of itself by integer marker ids on its cells and facets; a
`Marker` gives one of them a name. Markers on the cells name subdomains, markers on
the facets name parts of the boundary. Geometries answer which markers they carry
(`Geometry.subdomain_markers`, `Geometry.boundary_markers`) and whether marker ids
cover all of them (`Geometry.covers_cells`, `Geometry.covers_boundary`).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Marker:
    """A named piece of a mesh: its name, marker id and the dimension of the
    entities it marks."""

    name: str
    id: int
    dim: int
