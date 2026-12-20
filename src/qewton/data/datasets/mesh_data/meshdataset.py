from typing import Any
import numpy as np
from qewton.config.variables import Variable
from qewton.geometries.discrete.meshes.mesh import Mesh
from qewton.data.datasets.base import DataSet
from qewton.backends.base import ComputingBackend
from qewton.config.data_configurations.base import DataConfiguration
from qewton.config.axes import BatchAxes, FeatureAxes, GeometryAxes, AxesDim


class MeshDataset(DataSet):
    def __init__(
        self,
        meshes: list[Mesh],
        data: list[list[Any]],
        feature_variables: list[Variable],
        geometry_variable: Variable | None = None,
    ):
        self.meshes = meshes
        self.data = data
        self.feature_variables = feature_variables
        if geometry_variable is not None:
            self.geometry_variable = geometry_variable
        else:
            d = self.meshes[0].vertices.shape[1]
            self.geometry_variable = Variable("x", d)

        self.backend = meshes[0].backend
        self._check_data_shapes(meshes, data, feature_variables)
        self._check_data_types()
        self._build_data_config()

        sample_sizes = []
        for i in range(len(meshes)):
            sample_sizes.append(data[0][i].shape[0])

        sample_sizes = np.array(sample_sizes)
        self.mesh_index = np.repeat(
            np.arange(len(sample_sizes)), sample_sizes
        )  # [0 0 0 1 1 2 2 2 2 2]
        first = np.cumsum(sample_sizes) - sample_sizes
        self.position = (
            np.arange(sample_sizes.sum()) - first[self.mesh_index]
        )  # [0 1 2 0 1 0 1 2 3]

    def _check_data_shapes(self, meshes, data, feature_variables):
        # checking data
        if len(meshes) == 0:
            raise ValueError("There are no meshes.")

        if len(data) != len(feature_variables):
            raise ValueError("Data and feature variables differ in length.")

        for i in range(len(feature_variables)):
            if len(meshes) != len(data[i]):
                raise ValueError("Variable doesn't have data for all meshes.")

        for i in range(len(feature_variables)):
            for j in range(len(meshes)):
                if data[i][j].shape[1] != meshes[j].vertex_count:
                    raise ValueError(f"Data_{i}{j} doesn't fit mesh_{j}.")

                if data[0][j].shape[0] != data[i][j].shape[0]:
                    raise ValueError(
                        "Batch size must be the same for all variables of a mesh."
                    )

                if feature_variables[i].dim != data[i][j].shape[2]:
                    raise ValueError(
                        f"Dimension of {feature_variables[i].name} must be the same for all variables of a mesh."
                    )

        # the meshes' coordinates differ in dimension
        dim_0 = self.meshes[0].vertices.shape[1]
        for j in range(len(self.meshes)):
            dim = self.meshes[j].vertices.shape[1]
            if dim_0 != dim:
                raise ValueError(
                    f"Meshes' coordinates differ in dimension. mesh_{j} has dimension {dim}, not {dim_0}."
                )

    # tensors and meshes don't all share one backend (like ArrayLikeDataSet._check_data_types),
    def _check_data_types(self):
        """Raises a TypeError if a data item is not a tensor of the backend."""
        for mesh in self.meshes:
            if self.backend != mesh.backend:
                raise ValueError("The tensors and meshes don't all share one backend.")

        for inner_data in self.data:
            for d in inner_data:
                if not isinstance(d, self.backend.default_dtype):
                    raise TypeError(
                        f"{self.backend.__name__} only handles "
                        f"{self.backend.default_dtype.__name__}, not {type(d).__name__}."
                    )

    # variable names repeat
    def _check_variables(self):
        for i in range(len(self.feature_variables)):
            for j in range(i + 1, len(self.feature_variables)):
                if self.feature_variables[i].name == self.feature_variables[j].name:
                    raise ValueError("Variable names repeated.")
            # or one equals the geometry variable
            if self.feature_variables[i] == self.geometry_variable:
                raise ValueError("Variable equals the geometry variable.")

    def _build_data_config(self):
        vertex_axes = GeometryAxes(shape=(AxesDim(None),))
        batch_axes = BatchAxes(None)
        data_config_geometry = DataConfiguration(
            batch_axes, vertex_axes, FeatureAxes(self.geometry_variable)
        )

        self._data_configs = [data_config_geometry]
        for i in range(len(self.feature_variables)):
            dc = DataConfiguration(
                batch_axes, vertex_axes, FeatureAxes(self.feature_variables[i])
            )
            self._data_configs.append(dc)

    @property
    def data_configs(self) -> list[DataConfiguration]:
        """Returns the data configurations for the data stored in this dataset."""
        return self._data_configs


# Stores meshes, data, backend and two integer arrays:
# mesh_index: the mesh of each samples
# position: the sample's row in its mesh's tensor
# Both come from np.repeat and np.cumsum over the batchsize

# Tests: on two meshes of different size,
# check len, mesh_index and position,
# plus one test per check
