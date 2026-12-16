"""Geometry layer: coordinates and the sets constraints hold on.

- `sets.py`: the set classes, each answering the questions about its structure,
  and the checks of their coordinates;
- `declarations.py`: `Partition` and `Periodic`, declarations about sets;
- `from_geometries.py`: sets of `qewton.geometries` geometries and their markers.
"""

from qewton.new_equations.geometry.declarations import Partition, Periodic
from qewton.new_equations.geometry.from_geometries import (
    boundary_parts,
    domain,
    subdomains,
)
from qewton.new_equations.geometry.sets import (
    Boundary,
    Domain,
    Interface,
    Part,
    Product,
    SetNode,
    Slice,
    check_coordinate,
    check_coordinate_product,
    check_set,
    coordinates_text,
    with_factors,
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
    "check_coordinate",
    "check_coordinate_product",
    "check_set",
    "coordinates_text",
    "domain",
    "subdomains",
    "with_factors",
]
