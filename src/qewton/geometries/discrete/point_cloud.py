from __future__ import annotations
import math

from qewton.config.variables import Variable
from qewton.geometries.base import Geometry, DiscreteGeometry, Structure
from qewton.backends.base import TensorType, ComputingBackend
from qewton.config.devices import Device, cpu
from qewton.config.dtypes import Bool
from qewton.backends.selection import backend_or_in_use


class PointCloud(DiscreteGeometry[TensorType]):
    """A discrete collection of points.

    Args:
        variable (Variable): The variable connected to this geometry.
        discretization_points (TensorType): The discrete points contained in this
            point cloud.
        discretization_of (Geometry | None, optional): The geometry this
            mesh is a discretization of. Defaults to None.
        backend (type[ComputingBackend[TensorType]], optional):
            Defaults to the backend in use.
    """

    def __init__(
        self,
        variable: Variable,
        discretization_points: TensorType,
        discretization_of: Geometry | None = None,
        backend: type[ComputingBackend[TensorType]] | None = None,
        name: str | None = None,
    ):
        backend = backend_or_in_use(backend)
        super().__init__(
            # Excludes the trailing coordinate-component axis, same
            # convention as MeshGeometry (mesh.vertices.shape[0]) and
            # GridGeometry (point_grid.shape[:-1]) - a DiscreteGeometry's
            # own shape is "which point", never the point's own coordinate
            # components.
            shape=discretization_points.shape[:-1],
            variable=variable,
            dim=variable.dim,
            discretization_points=backend.build_tensor(discretization_points),
            backend=backend,
            name=name,
        )
        self.discretization_of = discretization_of

    @property
    def structure(self) -> Structure:
        return Structure.POINTS

    @property
    def topological_dim(self) -> int:
        return 0

    @property
    def cells(self) -> None:
        return None

    def _move_data(self, device: Device | str) -> None:
        self.discretization_points = self.backend.to(
            self.discretization_points, device=device
        )

    def _get_volume(self):
        bounding_box = self.bounding_box()
        side_dist = bounding_box[1::2] - bounding_box[::2]
        return math.prod(side_dist)

    def create_boundary(self):
        raise NotImplementedError("Point clouds dont have a boundary.")

    def sample_random_uniform_from_discretization(
        self, n_points: int, device: Device | str = cpu
    ) -> TensorType:
        point_count = len(self.discretization_points)
        idx = self.backend.random.choice(
            point_count,
            shape=n_points,
            replace=(n_points > point_count),
            device=self.device,
        )
        return self._moved_to(self.discretization_points[idx], device)

    def sample_grid_from_discretization(
        self, n_points: int, device: Device | str = cpu
    ) -> TensorType:
        target_device, device = device, self.device
        # TODO: Could be done distance based
        point_count = len(self.discretization_points)
        if n_points <= point_count:
            return self._moved_to(self.discretization_points[:n_points], target_device)

        reps = n_points // point_count
        rem = n_points % point_count

        base = self.backend.math.tile(self.discretization_points, (reps, 1))

        extra_idx = self.backend.random.permutation(point_count, device=device)[:rem]
        extra = self.discretization_points[extra_idx]

        return self._moved_to(self.backend.math.vstack([base, extra]), target_device)

    def _sample_random_uniform(
        self, n_points: int, device: Device | str = cpu
    ) -> TensorType:
        return self.sample_random_uniform_from_discretization(
            n_points=n_points, device=device
        )

    def _sample_grid(self, n_points: int, device: Device | str = cpu) -> TensorType:
        return self.sample_grid_from_discretization(n_points=n_points, device=device)

    def _contains(self, points):
        points_device = self._device_of(points)
        points = self._moved_to(points, self.device)
        # a point is contained if all its coordinates equal those of one
        # discretization point
        math = self.backend.math
        known = self.discretization_points.reshape(-1, points.shape[-1])
        equal = math.all(points[:, None, :] == known[None, :, :], axis=2)
        point_check = math.any(equal, axis=1)[:, None]
        return self._moved_to(point_check, points_device, warn=False)
