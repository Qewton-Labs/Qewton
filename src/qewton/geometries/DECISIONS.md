# Geometries: Design Decisions

## Product geometries are meshed factor by factor
`ProductGeometry.create_mesh` meshes each factor separately and combines the
factor meshes into a `ProductMeshGeometry`. The product vertices are ordered
with the first factor varying slowest, so the vertex axis can be reshaped to
one axis per factor. The full simplex mesh is triangulated (staircase
triangulation, factor cell vertices sorted by global index for a conforming
mesh) only when `mesh` is accessed, since many uses only need the vertices.

## A geometry's shape tells its factors
A discrete product keeps each factor's shape, the first factor slowest, so
every factor occupies a block of the shape and can be split off by a
reshape (e.g. `(100, 92)` for 100 times of 92 points). Its structure
follows from the factors: a product of rectilinear grids is a grid, of
point sets a point set, anything else the mesh of the products of factor
cells. A rectilinear `GridGeometry` answers `factors` with its axes, so a
grid can be sliced without being built as a product; a curvilinear grid is
no product of point sets and has no factors. A point filter is no product
either and stays with the grid; its factors have none.

## Mesh availability is checked via the `mesh` attribute
Code that needs a mesh (e.g. plotting) checks `getattr(geometry, "mesh", None) is not None`
instead of the geometry's class. A `SampledGeometry` exposes a mesh only when
its current points have cell connectivity, and consumers do not need to know
about it.

## Geometries have an explicit device, like nodes
A geometry can keep its data (e.g. mesh vertices, a center or corners) on a
GPU, so that `contains` or sampling many points runs there without
transfers. `geometry.device` tells where the data is, and only an explicit
`to(device)` changes it, never another method. `to()` also moves related
geometries: a boundary and its domain, the factors of a product, the parts of
a union, cut or intersection. Nodes owning a geometry move it in their own
`to()` (a `PointSampler`, a `MeshInterpolationNode`). Copying meshes per
device instead would duplicate data and break identity checks, e.g. of a
`MeshGeometry` in a data configuration.

Methods called with points or a `device` on another device than the
geometry still compute correctly, without changing the geometry:
- Continuous geometries bring their few constants (corners, center, ...) to
  the points' device and compute there.
- Discrete geometries (meshes, grids, point clouds) compute on their own
  device: points are brought there and the result is moved back. Since that
  transfer can be costly, it issues a `DeviceTransferWarning` suggesting
  `to(device)`.

## Public methods in the base class, implementations in the geometries

`Geometry` and `BoundaryGeometry` define `sample_random_uniform`,
`sample_grid`, `contains`, `normal` and `create_mesh`; a concrete geometry
implements `_sample_random_uniform`, `_sample_grid`, `_contains`, `_normal`
and `_create_mesh`. The public methods run the implementations on the
device of the call (the `device` argument, or that of the points for
`contains`): a backend computing elsewhere by default (TensorFlow, on its
first GPU) is told so once per call (backends DECISIONS, "Placement of computations").

## Samplers mesh their own geometry
A `PointSampler` meshes its geometry for visualization and caches the mesh
per resolution and device. The `SampledGeometry` it updates only holds the
current points and is shared between copies of the sampler (see above), so it
keeps no reference to a geometry: a deep copy of a sampler, e.g. one tuning
trial, meshes and moves only its own geometry.

## `create_mesh(device)` creates new data on `device`
Every geometry that creates new mesh data creates it on the requested
device. An already discrete geometry (e.g. a loaded `MeshGeometry`) returns
itself unchanged instead of a copy. Code that needs the points on a device
moves the points it hands on, e.g. a `PointSampler` in mesh mode moves the
mesh vertices to its mesh device.

## Geometries have names
A geometry has a `name` (given to the constructor or set with `named()`,
e.g. for the result of an operation), which defaults to its class name. The
equations take the names of their sets from it (`qewton.equations.domain`),
and the marker labels of a mesh name the parts of its boundary and its
subdomains. Since sets are told apart by name, two different geometries of
one problem need different names; the equations check that. The name is a
plain attribute, so it is saved with the geometry; one saved before names
existed falls back to the class name.
