"""Meshes shared by the tests: the unit square of two triangles with marked sides and
cells."""

from qewton.config.variables import Variable
from qewton.geometries.discrete.mesh import Mesh
from qewton.geometries.discrete.mesh_geometry import MeshGeometry

SIDES = {
    "bottom": (1, (0, 1)),
    "right": (2, (1, 2)),
    "top": (3, (2, 3)),
    "left": (4, (3, 0)),
}


def unit_square(x: Variable, sides=tuple(SIDES), name: str | None = None) -> MeshGeometry:
    """The unit square in `x` as two triangles, "lower" and "upper", with the given
    sides marked."""
    labels = {side: (SIDES[side][0], 1) for side in sides}
    labels |= {"lower": (5, 2), "upper": (6, 2)}
    mesh = Mesh(
        vertices=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        cells=[[0, 1, 2], [0, 2, 3]],
        cell_markers=[5, 6],
        faces=[list(SIDES[side][1]) for side in sides],
        face_markers=[SIDES[side][0] for side in sides],
        marker_labels=labels,
    )
    return MeshGeometry(x, mesh, name=name)
