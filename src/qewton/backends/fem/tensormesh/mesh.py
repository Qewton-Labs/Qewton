"""Meshes and measures of the TensorMesh backend."""

from __future__ import annotations

from xml.etree import ElementTree
from pathlib import Path
from typing import Any

import meshio
import numpy as np

from qewton.backends.fem.mesh import MeshBackend
from qewton.backends.fem.tensormesh._common import (
    SIMPLEX_ELEMENT_TYPES,
    Measure,
    element_type,
)
from qewton.backends.fem.tensormesh._dependencies import tensormesh, torch


def _native(array: np.ndarray) -> np.ndarray:
    # Some formats (e.g. legacy VTK) are big-endian, which torch cannot import.
    return array.astype(array.dtype.newbyteorder("="), copy=False)


def _from_meshio(mesh: meshio.Mesh, reorder: bool = False):
    """Wrap a meshio mesh, refusing meshes TensorMesh would silently flatten."""
    dimensions = tensormesh.element.element_type2dimension
    dimension = max((dimensions.get(block.type, 0) for block in mesh.cells), default=0)
    dropped = np.asarray(mesh.points)[:, dimension:]
    if dropped.size and np.ptp(dropped, axis=0).max() > 0:
        raise NotImplementedError(
            f"The mesh has {dimension}D elements in a higher-dimensional space; "
            "embedded surface or curve meshes are not supported."
        )
    mesh.points = _native(np.asarray(mesh.points))
    for block in mesh.cells:
        block.data = _native(np.asarray(block.data))
    mesh.point_data = {key: _native(value) for key, value in mesh.point_data.items()}
    mesh.cell_data = {
        key: [_native(value) for value in values]
        for key, values in mesh.cell_data.items()
    }
    return tensormesh.Mesh(mesh, reorder=reorder)


def _check_mesh_name(path: Path, mesh_name: str) -> None:
    """A named mesh exists in XDMF files only; meshio reads the file's one grid."""
    if path.suffix.lower() != ".xdmf":
        raise ValueError(
            f"A mesh name selects a grid of an XDMF file; {path.name} has no names."
        )
    names = [
        grid.get("Name")
        for grid in ElementTree.parse(path).getroot().iter()
        if grid.tag.rsplit("}", 1)[-1] == "Grid"
    ]
    if mesh_name not in names:
        raise ValueError(f"{path.name} has no mesh named {mesh_name!r}: {names}.")
    if len(names) > 1:
        raise NotImplementedError(
            "TensorMesh reads XDMF files through meshio, which reads one grid; this "
            f"file has {len(names)}."
        )


def _mesh_from_domain(domain: Any, resolution: int):
    # Imported lazily: qewton.geometries imports qewton.backends (circular).
    # pylint: disable=import-outside-toplevel
    from qewton.geometries.continuous.base import ContinuousGeometry
    from qewton.geometries.discrete.mesh_geometry import MeshGeometry

    if isinstance(domain, ContinuousGeometry):
        domain = domain.create_mesh(max_vertex_distance=resolution)
    if not isinstance(domain, MeshGeometry):
        if isinstance(domain, tensormesh.Mesh):
            return domain
        raise TypeError("TensorMesh requires a Qewton MeshGeometry or tensormesh.Mesh.")
    for markers in ("cell_markers", "face_markers"):
        if getattr(domain.mesh, markers, None) is not None:
            raise NotImplementedError(
                f"The mesh has {markers.replace('_', ' ')}, which TensorMesh cannot "
                "carry over yet: register them as point or side sets of the "
                "tensormesh.Mesh instead."
            )

    dimension = domain.topological_dim
    if (
        dimension not in SIMPLEX_ELEMENT_TYPES
        or domain.mesh.cells.shape[1] != dimension + 1
    ):
        raise NotImplementedError(
            "TensorMesh supports linear simplex meshes in one, two, or three "
            "dimensions."
        )

    vertices = domain.mesh.vertices
    # float64 keeps the assembled systems accurate enough for tight solver tolerances.
    points = np.asarray(domain.backend.to_numpy(vertices), dtype=np.float64)
    cells = np.asarray(domain.backend.to_numpy(domain.mesh.cells), dtype=np.int64)
    cell_type = SIMPLEX_ELEMENT_TYPES[dimension]
    mesh = _from_meshio(meshio.Mesh(points=points, cells=[(cell_type, cells)]))
    # The conversion goes through numpy; put the mesh back where the geometry lives.
    if isinstance(getattr(vertices, "device", None), torch.device):
        mesh = mesh.to(vertices.device)
    return mesh


def _measure(mesh: Any, kind: str, subdomain_marker: Any) -> Measure:
    if subdomain_marker is not None:
        raise NotImplementedError(f"Marked {kind} measures are not supported yet.")
    return Measure(mesh, kind)


class TensorMeshMeshBackend(MeshBackend):
    """A Backend that implements mesh-related operations for TensorMesh.

    Meshes are ``tensormesh.Mesh`` objects. Named point and side sets of a mesh
    select nodes for Dirichlet conditions (see `build_dirichlet`); entity markers,
    submeshes, refinement and facet indices are not supported.
    """

    # region Mesh creation and refinement
    @staticmethod
    def load_mesh(path: str | Path, mesh_name: str | None = None) -> Any:
        """Reads a mesh file with meshio. `mesh_name` names the grid of an XDMF file
        (as for FEniCSx); it is checked, and a file with several grids is refused."""
        path = Path(path)
        if mesh_name is not None:
            _check_mesh_name(path, mesh_name)
        return _from_meshio(meshio.read(path), reorder=True)

    @staticmethod
    def create_mesh(domain: Any, resolution: int) -> tuple[Any, None, None]:
        """Creates a TensorMesh mesh from a Qewton geometry; it has no cell or facet
        tags, and a geometry with markers is refused."""
        return _mesh_from_domain(domain, resolution), None, None

    @staticmethod
    def refine_mesh(mesh: Any) -> Any:
        raise NotImplementedError("Mesh refinement is not supported by TensorMesh.")

    @staticmethod
    def coarsen_mesh(mesh: Any) -> Any:
        raise NotImplementedError("Mesh coarsening is not supported by TensorMesh.")

    @staticmethod
    def mark_mesh(
        mesh: Any,
        marker_condition: Any,
        marker: int,
        dim: int,
        marker_tag_function: Any | None = None,
        boundary_only: bool = False,
    ) -> Any:
        raise NotImplementedError("Mesh entity markers are not supported yet.")

    @staticmethod
    def load_marker(
        mesh: Any, path: str | Path, marker_dim: int, marker_name: str | None = None
    ) -> Any:
        raise NotImplementedError("Loading named mesh markers is not supported yet.")

    @staticmethod
    def get_mesh_coordinates(mesh: Any) -> Any:
        return mesh.points

    @staticmethod
    def get_mesh_elements(mesh: Any) -> Any:
        return mesh.cells[element_type(mesh)]

    @staticmethod
    def get_subdomain(mesh: Any, marker_fn: Any, marker: int, dim: int) -> Any:
        raise NotImplementedError("Submeshes are not supported yet.")

    # endregion

    # region Measure
    @staticmethod
    def volume_measure(mesh: Any, subdomain_marker: Any = None) -> Any:
        return _measure(mesh, "volume", subdomain_marker)

    @staticmethod
    def boundary_measure(mesh: Any, subdomain_marker: Any = None) -> Any:
        return _measure(mesh, "boundary", subdomain_marker)

    @staticmethod
    def interface_measure(mesh: Any, subdomain_marker: Any = None) -> Any:
        return _measure(mesh, "interface", subdomain_marker)

    # endregion

    # region Boundary information
    @staticmethod
    def get_mesh_boundaries(mesh: Any) -> Any:
        raise NotImplementedError("Boundary facet indices are not exposed yet.")

    @staticmethod
    def get_boundary_facets(mesh: Any, marker_tags: Any, marker: int) -> Any:
        raise NotImplementedError("Boundary facet markers are not supported yet.")

    # endregion
