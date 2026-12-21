"""Extractor layer: the groups of features read from a task, each name enum next to
its extractor.

- `task.py`: `TaskFeatures`, the direction, batch kind and roles (`TaskFeature`);
- `equations.py`: `EquationFeatures`, the type and structure of the equations
  (`EquationFeature`);
- `geometry.py`: `GeometryFeatures`, the spatial sets and their geometries
  (`GeometryFeature`, `DomainKind`);
- `data.py`: `DataFeatures`, the amount and layout of the array data
  (`DataFeature`), read per function by `DataLayout`; `sides` sorts it into inputs
  and outputs (`Side`).

Fingerprints list the groups in the order of these imports.
"""

from qewton.problems.fingerprint.extractors.task import TaskFeature, TaskFeatures
from qewton.problems.fingerprint.extractors.equations import (
    EquationFeature,
    EquationFeatures,
)
from qewton.problems.fingerprint.extractors.geometry import (
    DomainKind,
    GeometryFeature,
    GeometryFeatures,
)
from qewton.problems.fingerprint.extractors.data import (
    DataFeature,
    DataFeatures,
    DataLayout,
    Discretization,
    GridSpacing,
    Side,
    sides,
)

__all__ = [
    "DataFeature",
    "DataFeatures",
    "DataLayout",
    "Discretization",
    "DomainKind",
    "GridSpacing",
    "Side",
    "sides",
    "EquationFeature",
    "EquationFeatures",
    "GeometryFeature",
    "GeometryFeatures",
    "TaskFeature",
    "TaskFeatures",
]
