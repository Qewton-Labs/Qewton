"""What the sets of the equations read from a geometry's markers.

A mesh geometry can name pieces of itself: `mesh.marker_labels` maps a name to a
marker id and the dimension of the entities it marks. Markers on the cells of the
mesh name subdomains, markers on facets name parts of the boundary. This module is
the only place that reads them, so that the set classes do not depend on how a
geometry stores its markers. A geometry without a mesh (a continuous one) has none.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Marker:
    """A named piece of a geometry: its name, marker id and entity dimension."""

    name: str
    id: int
    dim: int


def _mesh(geometry: Any) -> Any:
    return getattr(geometry, "mesh", None)


def topological_dim(geometry: Any) -> int | None:
    """The dimension of the cells of a mesh geometry, None without a mesh."""
    if _mesh(geometry) is None:
        return None
    return getattr(geometry, "topological_dim", None)


def markers(geometry: Any) -> tuple[Marker, ...]:
    """The named markers of a geometry, in the order they were declared."""
    labels = getattr(_mesh(geometry), "marker_labels", None) or {}
    return tuple(
        Marker(str(name), int(marker), int(dim)) for name, (marker, dim) in labels.items()
    )


def cell_markers(geometry: Any) -> tuple[Marker, ...]:
    """The markers of subdomains: those on the cells."""
    dim = topological_dim(geometry)
    return tuple(m for m in markers(geometry) if dim is not None and m.dim == dim)


def facet_markers(geometry: Any) -> tuple[Marker, ...]:
    """The markers of boundary parts: those on facets."""
    dim = topological_dim(geometry)
    return tuple(m for m in markers(geometry) if dim is not None and m.dim == dim - 1)


def _numpy(geometry: Any, tensor: Any) -> np.ndarray | None:
    if tensor is None:
        return None
    return np.asarray(geometry.backend.to_numpy(tensor))


def covers_cells(geometry: Any, ids: set[int]) -> bool:
    """Whether every cell of the mesh carries one of the marker ids."""
    marked = _numpy(geometry, getattr(_mesh(geometry), "cell_markers", None))
    return marked is not None and bool(np.isin(marked, list(ids)).all())


def covers_boundary(geometry: Any, ids: set[int]) -> bool:
    """Whether every boundary facet of the mesh is marked with one of the ids."""
    mesh = _mesh(geometry)
    boundary = _numpy(geometry, getattr(mesh, "boundary_faces", None))
    faces = _numpy(geometry, getattr(mesh, "faces", None))
    marks = _numpy(geometry, getattr(mesh, "face_markers", None))
    if boundary is None or faces is None or marks is None:
        return False
    marked = {tuple(sorted(face)) for face, mark in zip(faces, marks) if mark in ids}
    return all(tuple(sorted(face)) in marked for face in boundary)
