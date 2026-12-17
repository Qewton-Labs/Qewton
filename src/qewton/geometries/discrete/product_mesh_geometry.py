"""Discrete Cartesian products of meshes and point sets."""

from __future__ import annotations
from itertools import permutations

import numpy as np

from qewton.config.variables import Variable
from qewton.config.devices import Device, cpu
from qewton.backends.base import TensorType, ComputingBackend
from qewton.geometries.base import Geometry, DiscreteGeometry, Structure
from qewton.geometries.discrete.meshes.mesh import Mesh
from qewton.geometries.discrete.meshes.mesh_geometry import MeshGeometry
from qewton.backends.selection import backend_or_in_use


def _as_numpy(data, backend) -> np.ndarray:
    if isinstance(data, np.ndarray):
        return data
    return np.asarray(backend.to_numpy(data))


def factor_cells(factor: DiscreteGeometry) -> np.ndarray:
    """Return the cells of a discrete factor as an integer array.

    A factor without cells (e.g. a point set, or the two end points of an
    interval boundary) contributes each point as a 0-simplex.

    Args:
        factor: A discrete geometry; its points are indexed row-major over
            its shape.

    Returns:
        np.ndarray: The cells, shape ``(n_cells, simplex_dim + 1)``.
    """
    cells = factor.cells
    if cells is None or cells.ndim < 2 or cells.shape[0] == 0:
        return np.arange(_n_points(factor)).reshape(-1, 1)
    return np.asarray(cells).astype(np.int64)


def _n_points(factor: DiscreteGeometry) -> int:
    return int(np.prod(tuple(factor.shape)))


def _staircase_paths(simplex_dims: list[int]) -> np.ndarray:
    # Local vertex indices of every simplex in the staircase triangulation
    # of a product of simplices with the given dimensions. Each simplex is a
    # monotone lattice path from (0, ..., 0) to `simplex_dims`, advancing one
    # factor per step. Shape (n_paths, sum(simplex_dims) + 1, n_factors).
    steps = [i for i, d in enumerate(simplex_dims) for _ in range(d)]
    paths = []
    for order in sorted(set(permutations(steps))):
        position = [0] * len(simplex_dims)
        path = [tuple(position)]
        for factor_idx in order:
            position[factor_idx] += 1
            path.append(tuple(position))
        paths.append(path)
    return np.asarray(paths, dtype=np.int64).reshape(
        -1, len(steps) + 1, len(simplex_dims)
    )


def product_cells(factors: list) -> np.ndarray:
    """Return the simplex cells of the Cartesian product of discrete
    factors.

    Vertices are indexed in product order (first factor slowest), matching
    :func:`product_points`.

    Args:
        factors: Discrete factor geometries.

    Returns:
        np.ndarray: The cells, shape ``(n_cells, sum(simplex_dim_i) + 1)``.

    Notes:
        Every product of factor cells is split by the staircase triangulation.
        Each factor cell's vertices are sorted by their global index, which
        keeps the triangulation conforming across neighboring product cells.
    """
    cells = [np.sort(factor_cells(f), axis=1) for f in factors]
    sizes = [_n_points(f) for f in factors]
    strides = np.cumprod([1] + sizes[::-1])[:-1][::-1]
    paths = _staircase_paths([c.shape[1] - 1 for c in cells])

    cell_combos = np.stack(
        np.meshgrid(*[np.arange(len(c)) for c in cells], indexing="ij"), axis=-1
    ).reshape(-1, len(cells))

    global_idx = np.zeros((len(cell_combos), *paths.shape[:2]), dtype=np.int64)
    for i, (factor_cell, stride) in enumerate(zip(cells, strides)):
        corners = factor_cell[cell_combos[:, i]]  # (n_combos, d_i + 1)
        global_idx += corners[:, paths[:, :, i]] * stride
    return global_idx.reshape(-1, paths.shape[1])


def product_points(factors: list) -> np.ndarray:
    """Return the vertices of the Cartesian product of factor meshes.

    Args:
        factors: Meshed factor geometries, each with a ``mesh`` and a
            ``backend``.

    Returns:
        np.ndarray: The vertices in product order (first factor slowest), shape
            ``(prod(n_i), sum(dim_i))``.
    """
    vertices = [_as_numpy(f.mesh.vertices, f.backend) for f in factors]
    sizes = [len(v) for v in vertices]
    columns = []
    for i, v in enumerate(vertices):
        shape = [1] * len(vertices) + [v.shape[-1]]
        shape[i] = sizes[i]
        columns.append(np.broadcast_to(v.reshape(shape), (*sizes, v.shape[-1])))
    return np.concatenate(columns, axis=-1).reshape(
        -1, sum(v.shape[-1] for v in vertices)
    )


class ProductMeshGeometry(DiscreteGeometry[TensorType]):
    """Cartesian product of meshed geometries.

    Used e.g. as the discretization of a space-time domain. The vertices
    are all combinations of the factor vertices in product order, with the
    first factor varying slowest, so reshaping the vertex axis to
    `factor_shape` gives one axis per factor.

    Args:
        factors: The meshed factor geometries (at least two), each with a
            ``mesh`` and a ``variable``, e.g.
            :class:`~qewton.geometries.discrete.meshes.mesh_geometry.MeshGeometry`.
        variable: The variable of the product. Defaults to the composition of
            the factor variables. Its dimension must equal the summed factor
            dimensions.
        discretization_of: The geometry this mesh discretizes.
        device: The device the vertices and cells are created on.
        backend: The backend used for computations.

    Raises:
        ValueError: If fewer than two factors are given.

    Attributes:
        factors (list of DiscreteGeometry): The meshed factor geometries; a
            factor that is no discrete geometry (e.g. the boundary of a
            mesh) as a MeshGeometry of its mesh.
        device (Device or str): The device of the vertices and cells.
        factor_shape (tuple of int): Number of vertices of each factor.
        mesh (Mesh): The simplex mesh of the full product, built on first
            access. Accessing it raises :class:`ValueError` if the product has
            more than three dimensions.
    """

    def __init__(
        self,
        factors: list,
        variable: Variable | None = None,
        discretization_of: Geometry | None = None,
        device: Device | str = cpu,
        backend: type[ComputingBackend[TensorType]] | None = None,
    ):
        if len(factors) < 2:
            raise ValueError("A product mesh needs at least two factors.")
        if backend is None:
            backend = factors[0].backend
        if variable is None:
            variable = Variable.compose([f.variable for f in factors])
        points = product_points(factors)
        assert (
            points.shape[-1] == variable.dim
        ), "Dimension of the variable must match the summed factor dimensions."
        super().__init__(
            shape=(len(points),),
            variable=variable,
            dim=variable.dim,
            discretization_points=backend.build_tensor(points, device=device),
            backend=backend,
        )
        # A meshed factor that is no discrete geometry itself (e.g. the
        # boundary of a mesh) is kept as the discrete geometry of its mesh.
        self._factors = [
            (
                f
                if isinstance(f, DiscreteGeometry)
                else MeshGeometry(
                    f.variable, f.mesh, discretization_of=f, backend=f.backend
                )
            )
            for f in factors
        ]
        self.discretization_of = discretization_of
        self._device = device
        self._mesh: Mesh | None = None

    @property
    def factors(self) -> list:
        return self._factors

    def subproduct(self, factors: list) -> ProductMeshGeometry:
        """See :meth:`~qewton.geometries.base.DiscreteGeometry.subproduct`."""
        return ProductMeshGeometry(factors, device=self._device, backend=self.backend)

    @property
    def structure(self) -> Structure:
        return Structure.MESH

    @property
    def topological_dim(self) -> int:
        return sum(f.topological_dim for f in self.factors)

    @property
    def cells(self) -> np.ndarray:
        return _as_numpy(self.mesh.cells, self.backend)

    @property
    def factor_shape(self) -> tuple[int, ...]:
        return tuple(len(f.mesh.vertices) for f in self.factors)

    @property
    def mesh(self) -> Mesh:
        if self._mesh is None:
            if self.dim > 3:
                raise ValueError(
                    f"The product of {[f.variable.name for f in self.factors]} is "
                    f"{self.dim}-dimensional, but meshes are supported up to 3D."
                )
            self._mesh = Mesh(
                vertices=self.discretization_points,
                cells=product_cells(self.factors),
                backend=self.backend,
                device=self.device,
            )
        return self._mesh

    def _create_mesh(
        self, max_vertex_distance=None, device: Device = cpu
    ) -> ProductMeshGeometry:
        """Return this geometry, which is already a mesh.

        Args:
            max_vertex_distance (float or dict or None): Ignored.
            device: Ignored.

        Returns:
            ProductMeshGeometry: This geometry.
        """
        return self

    def bounding_box(self):
        """Return the bounds of the product vertices.

        Returns:
            TensorType: Tensor of the form ``[axis_1_min, axis_1_max, ...]``.
        """
        points = _as_numpy(self.discretization_points, self.backend)
        bounds = np.stack([points.min(axis=0), points.max(axis=0)], axis=1)
        return self._bounds(bounds.reshape(-1))


def _factor_points(factor) -> np.ndarray:
    # A factor's points with its own structural shape kept, e.g.
    # (n_vertices, dim) for a mesh or (33, 33, dim) for a grid of points.
    mesh = getattr(factor, "mesh", None)
    if mesh is not None:
        return _as_numpy(mesh.vertices, factor.backend)
    if factor.discretization_points is None:
        raise ValueError(
            f"Factor {factor.variable.name} has neither a mesh nor "
            "discretization points."
        )
    return _as_numpy(factor.discretization_points, factor.backend)


class ProductDiscreteGeometry(DiscreteGeometry[TensorType]):
    """Cartesian product of discrete geometries.

    Used e.g. for reference data known on a grid of space points for each
    of a few parameter values, or for the axes of a rectilinear grid. Each
    factor keeps its own structural shape: factors of shapes ``(3,)`` and
    ``(33, 33)`` give a product of shape ``(3, 33, 33)``, the first factor
    varying slowest. The point coordinates are ordered as in `variable`,
    which may name the factors in a different order than `factors`.

    The connectivity of the whole product follows from the factors: a
    product of rectilinear grids is a rectilinear grid (``GRID``), a product
    of point sets a point set (``POINTS``), any other product the simplices
    of the products of factor cells (``MESH``; points of a factor without
    cells count as 0-simplices).

    Args:
        factors: Discrete geometries (at least two), each with a ``variable``
            and either ``discretization_points`` or a ``mesh``.
        variable: The variable of the product, composed of the factor variables
            in any order. Defaults to their composition in the order of
            `factors`.
        backend: The backend used for computations. Defaults to the backend of
            the first factor.

    Raises:
        ValueError: If fewer than two factors are given, a factor has no
            points, or `variable` does not consist of exactly the factor
            variables.

    Attributes:
        factors (list): The factor geometries.
        factor_shapes (list of tuple of int): The structural shape of each
            factor, in the order of `factors`.
    """

    def __init__(
        self,
        factors: list,
        variable: Variable | None = None,
        backend: type[ComputingBackend[TensorType]] | None = None,
    ):
        backend = backend_or_in_use(backend)
        if len(factors) < 2:
            raise ValueError("A product needs at least two factors.")
        backend = backend or factors[0].backend
        if variable is None:
            variable = Variable.compose([f.variable for f in factors])
        if variable.dim != sum(f.variable.dim for f in factors):
            raise ValueError(
                f"{variable.name} has dim={variable.dim}, but the factors "
                f"{[f.variable.name for f in factors]} sum up to "
                f"{sum(f.variable.dim for f in factors)} dimensions."
            )

        factor_points = [_factor_points(f) for f in factors]
        factor_shapes = [p.shape[:-1] for p in factor_points]
        shape = tuple(n for s in factor_shapes for n in s)
        points = np.empty((*shape, variable.dim), dtype=factor_points[0].dtype)
        offset = 0
        for f, p, s in zip(factors, factor_points, factor_shapes):
            try:
                columns = variable.get_slice(f.variable)
            except KeyError as e:
                raise ValueError(
                    f"Factor {f.variable.name} is not part of {variable.name}."
                ) from e
            # Broadcast the factor's own axes into its place in the product.
            index = (None,) * offset + (slice(None),) * len(s)
            index += (None,) * (len(shape) - offset - len(s)) + (slice(None),)
            points[..., columns] = np.broadcast_to(p[index], (*shape, p.shape[-1]))
            offset += len(s)

        super().__init__(
            shape=shape,
            variable=variable,
            dim=variable.dim,
            discretization_points=backend.build_tensor(points),
            backend=backend,
        )
        self._factors = list(factors)
        self._cells: np.ndarray | None = None

    @property
    def factors(self) -> list:
        return self._factors

    def subproduct(self, factors: list) -> ProductDiscreteGeometry:
        """See :meth:`~qewton.geometries.base.DiscreteGeometry.subproduct`;
        its variable is the part of this product's variable made of the
        factors' variables, else their composition."""
        return product_of(self.variable, factors, self.backend)

    @property
    def structure(self) -> Structure:
        structures = {f.structure for f in self.factors}
        if structures == {Structure.GRID}:
            return Structure.GRID
        if structures == {Structure.POINTS}:
            return Structure.POINTS
        return Structure.MESH

    @property
    def topological_dim(self) -> int:
        return sum(f.topological_dim for f in self.factors)

    @property
    def cells(self) -> np.ndarray | None:
        if self.structure is Structure.POINTS:
            return None
        if self._cells is None:
            self._cells = product_cells(self.factors)
        return self._cells

    @property
    def axis_components(self) -> tuple[int, ...]:
        """See :attr:`~qewton.geometries.base.DiscreteGeometry.axis_components`."""
        self._require_grid()
        components = []
        for factor in self.factors:
            offset = self.variable.get_slice(factor.variable).start or 0
            components += [offset + c for c in factor.axis_components]
        return tuple(components)

    def axis_coordinates(self) -> list[np.ndarray]:
        """See :meth:`~qewton.geometries.base.DiscreteGeometry.axis_coordinates`."""
        self._require_grid()
        return [c for f in self.factors for c in f.axis_coordinates()]

    def _require_grid(self) -> None:
        if self.structure is not Structure.GRID:
            raise ValueError(f"{self.variable.name} is no product of rectilinear grids.")

    @property
    def factor_shapes(self) -> list[tuple[int, ...]]:
        return [tuple(_factor_points(f).shape[:-1]) for f in self.factors]


def product_of(variable: Variable, factors: list, backend) -> ProductDiscreteGeometry:
    """The product of some factors of a product with the Variable
    `variable`.

    Args:
        variable: The Variable of the whole product.
        factors: Some of its factors (at least two), in their order.
        backend: The backend used for computations.

    Returns:
        ProductDiscreteGeometry: The product of `factors`; its variable is
            the node of `variable` whose leaves are those of the factors
            (e.g. ``x`` of ``t * x``), else their composition.
    """
    leaves = [leaf for f in factors for leaf in f.variable.leaves]
    node = _node_with_leaves(variable, leaves)
    return ProductDiscreteGeometry(factors, variable=node, backend=backend)


def _node_with_leaves(variable: Variable, leaves: list) -> Variable | None:
    if variable.leaves == leaves:
        return variable
    for child in variable.children:
        node = _node_with_leaves(child, leaves)
        if node is not None:
            return node
    return None
