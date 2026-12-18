from qewton.backends import TensorType
from qewton.backends.base import ComputingBackend
from qewton.config.axes import FeatureAxes, GeometryAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.variables import Variable
from qewton.geometries.base import DiscreteGeometry, Geometry
from qewton.geometries.discrete.mesh_geometry import MeshGeometry
from qewton.graphs.nodes import InputPort, Node, OutputPort
from qewton.backends.selection import backend_or_in_use
from qewton.backends.moving import BackendData


class MeshInterpolationNode(Node[TensorType]):
    """Interpolates a per-vertex mesh field onto the points of a target
    geometry, linearly (barycentric) within the simplex containing each
    point, e.g. onto a rectilinear GridGeometry, a point set or the vertices
    of another mesh. Points outside the mesh, and points a GridGeometry's
    point_filter excludes, are NaN.

    The source mesh geometry and target geometry are structural constants,
    fixed at construction time - like PointSampler.geometry, not something
    that varies per forward pass. Only the per-vertex field VALUES flow
    through the graph dynamically (e.g. a trained solution evaluated at each
    mesh vertex), so the output DataConfiguration is fully known here and
    built manually - the same pattern PointSampler/ConcatVariables use for
    ports whose config depends on constructor parameters rather than
    forward()'s type hints.

    Args:
        mesh_geometry (MeshGeometry): The source volumetric mesh.
        field_variable (Variable): The per-vertex field variable expected on
            the input port, and carried through unchanged to the output.
        target_geometry (DiscreteGeometry): Where to interpolate to - any
            geometry with discretization_points, of shape
            (*target_geometry.shape, mesh_geometry.variable.dim).
    """

    mesh_geometry: BackendData[MeshGeometry]
    target_geometry: BackendData[Geometry]

    def __init__(
        self,
        mesh_geometry: MeshGeometry,
        field_variable: Variable,
        target_geometry: DiscreteGeometry,
        name: str | None = None,
        backend: type[ComputingBackend[TensorType]] | None = None,
    ) -> None:
        if backend is None:
            backend = mesh_geometry.backend
        if backend is not mesh_geometry.backend:
            raise ValueError(
                f"MeshInterpolationNode uses the backend of its mesh geometry "
                f"({mesh_geometry.backend.__name__}), not {backend.__name__}."
            )
        self.mesh_geometry = mesh_geometry
        self.field_variable = field_variable
        self.target_geometry = target_geometry

        super().__init__(name=name or "MeshInterpolationNode", backend=backend)
        self.backend: type[ComputingBackend[TensorType]] = backend
        # Replace the ports _build_ports() inferred from forward()'s (bare,
        # untyped) signature - the real configs depend on constructor
        # parameters, not on forward()'s type hints.
        self._input_ports = [
            InputPort(
                DataConfiguration(
                    GeometryAxes(mesh_geometry), FeatureAxes(variable=field_variable)
                ),
                node=self,
                name="field",
            )
        ]
        self._output_ports = [
            OutputPort(
                DataConfiguration(
                    GeometryAxes(target_geometry), FeatureAxes(variable=field_variable)
                ),
                node=self,
                name="interpolated",
            )
        ]

    def to(self, device):
        """Move the source mesh and the target geometry to `device`.

        Args:
            device (Device | str): The target device.
        """
        self.mesh_geometry.to(device)
        self.target_geometry.to(device)

    def forward(self, field):
        dim = self.mesh_geometry.variable.dim
        points = self.backend.math.reshape(
            self.target_geometry.discretization_points, (-1, dim)
        )
        interpolated = self.mesh_geometry.interpolate_to(points, field)
        feature_shape = tuple(self.backend.math.shape(interpolated))[1:]
        interpolated = self.backend.math.reshape(
            interpolated, (*self.target_geometry.shape, *feature_shape)
        )

        point_filter = self.target_geometry.point_filter
        if point_filter is not None:
            # point_filter's shape is (*target_geometry.shape, 1) - reshape
            # its trailing axis to one singleton per feature dim instead, so
            # it broadcasts against `interpolated` whether the field is
            # scalar (no trailing axis at all) or multi-component.
            mask = self.backend.math.reshape(
                point_filter, self.target_geometry.shape + (1,) * len(feature_shape)
            )
            nan = self.backend.build_tensor(float("nan"))
            interpolated = self.backend.math.where(
                self.backend.math.logical_not(mask), nan, interpolated
            )

        return interpolated
