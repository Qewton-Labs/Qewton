"""Geometry layer: coordinates and the sets they span.

The set classes live in `sets.py`, together with the queries the other layers ask
about them (`boundary_of`, `depends_on`, ...) and the sets of geometries (`domain`,
`boundary_parts`, `subdomains`); `markers.py` reads the markers of a geometry, and
`coordinates.py` has `TimeVariable` and the helpers for coordinates, which are
config `Variable`s.
"""

from qewton.equations.geometry.coordinates import TimeVariable
from qewton.equations.geometry.sets import (
    Boundary,
    Domain,
    Interface,
    Part,
    Partition,
    Periodic,
    Product,
    SetNode,
    Slice,
    boundary_parts,
    domain,
    is_subset,
    marker_of,
    marker_partitions,
    subdomains,
)

__all__ = [
    "Boundary",
    "Domain",
    "Interface",
    "Part",
    "Partition",
    "Periodic",
    "Product",
    "SetNode",
    "Slice",
    "boundary_parts",
    "domain",
    "is_subset",
    "marker_of",
    "marker_partitions",
    "subdomains",
    "TimeVariable",
]
