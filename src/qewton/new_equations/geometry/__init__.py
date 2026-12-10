"""Geometry layer: coordinates and the sets constraints hold on.

- `coordinates.py`: `TimeVariable` and what the equations need of a `Variable`,
  such as a checked value of a coordinate;
- `sets.py`: the set classes, each answering the questions about its structure;
- `declarations.py`: `Partition` and `Periodic`, declarations about sets;
- `from_geometries.py`: sets of `qewton.geometries` geometries and their markers.
"""

from qewton.new_equations.geometry.coordinates import (
    Shape,
    TimeVariable,
    check_coordinate,
    check_coordinate_product,
    coordinate_factors,
    coordinate_value,
    coordinates_text,
    value_shape,
)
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
    check_set,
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
    "Shape",
    "Slice",
    "TimeVariable",
    "boundary_parts",
    "check_coordinate",
    "check_coordinate_product",
    "check_set",
    "coordinate_factors",
    "coordinate_value",
    "coordinates_text",
    "domain",
    "subdomains",
    "value_shape",
    "with_factors",
]
