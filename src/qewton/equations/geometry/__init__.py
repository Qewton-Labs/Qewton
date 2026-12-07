"""Geometry layer: coordinates and the sets they span.

- `coordinates.py`: `TimeVariable` and what the equations require of a `Variable`,
  such as `coordinate_factors` and `value_shape`;
- `sets.py`: the set classes, each answering the questions the other layers ask
  about its structure;
- `declarations.py`: `Partition` and `Periodic`, declarations about sets;
- `geometry_sets.py`: the sets of geometries (`domain`, `boundary_parts`,
  `subdomains`) and the partitions their markers declare.
"""

from qewton.equations.geometry.coordinates import (
    Shape,
    TimeVariable,
    check_coordinate,
    check_coordinate_product,
    coordinate_factors,
    coordinates_text,
    value_shape,
)
from qewton.equations.geometry.declarations import Partition, Periodic
from qewton.equations.geometry.geometry_sets import (
    boundary_parts,
    domain,
    marker_partitions,
    subdomains,
)
from qewton.equations.geometry.sets import (
    Boundary,
    Domain,
    Interface,
    Part,
    Product,
    SetNode,
    Slice,
    check_set,
    parts_among,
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
    "check_set",
    "domain",
    "marker_partitions",
    "parts_among",
    "subdomains",
    "with_factors",
    "Shape",
    "TimeVariable",
    "check_coordinate",
    "check_coordinate_product",
    "coordinate_factors",
    "coordinates_text",
    "value_shape",
]
