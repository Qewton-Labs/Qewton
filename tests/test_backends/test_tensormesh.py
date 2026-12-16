"""The TensorMesh backend: function spaces, weak forms, boundary conditions, solves."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# Skips the module where the backend's dependencies are missing or the module name
# 'tensormesh' belongs to another package (the import error says which).
pytest.importorskip("qewton.backends.fem.tensormesh", exc_type=ImportError)

# pylint: disable=wrong-import-position,wrong-import-order
import meshio
import tensormesh
import torch

from qewton.backends import TensorMeshBackend
from qewton.backends.fem.function_space import FunctionSpaceType
from qewton.backends.fem.solve import LinearSolverOptions
from qewton.backends.fem.tensormesh import SolverPlan
from qewton.backends.torch.base import TorchBackend
from qewton.config.variables import Variable
from qewton.geometries.discrete.mesh import Mesh as QewtonMesh
from qewton.geometries.discrete.mesh_geometry import MeshGeometry

B = TensorMeshBackend
CG = FunctionSpaceType.CG


# region Helpers
def square_triangles(n):
    """Corner points and triangles of the unit square split into n x n cells."""
    axis = np.linspace(0.0, 1.0, n + 1)
    x, y = np.meshgrid(axis, axis)
    points = np.column_stack([x.ravel(), y.ravel()])
    index = lambda i, j: j * (n + 1) + i
    triangles = []
    for j in range(n):
        for i in range(n):
            a, b, c, d = (
                index(i, j),
                index(i + 1, j),
                index(i + 1, j + 1),
                index(i, j + 1),
            )
            triangles += [[a, b, c], [a, c, d]]
    return points, np.array(triangles)


def p1_mesh(n=6):
    points, triangles = square_triangles(n)
    return tensormesh.Mesh(meshio.Mesh(points, [("triangle", triangles)]))


def p2_mesh(n=3):
    """The same square with quadratic triangles (Gmsh node ordering)."""
    corners, triangles = square_triangles(n)
    points, midpoints = list(corners), {}

    def midpoint(a, b):
        key = tuple(sorted((a, b)))
        if key not in midpoints:
            midpoints[key] = len(points)
            points.append((corners[a] + corners[b]) / 2)
        return midpoints[key]

    cells = [
        [a, b, c, midpoint(a, b), midpoint(b, c), midpoint(c, a)] for a, b, c in triangles
    ]
    mesh = meshio.Mesh(np.array(points), [("triangle6", np.array(cells))])
    return tensormesh.Mesh(mesh, reorder=True)


def all_nodes(x):
    return torch.ones_like(x[0], dtype=torch.bool)


def forms(mesh, order=1):
    """Space, trial/test functions and volume measure of a problem on `mesh`."""
    space = B.function_space.create_function_space(mesh, CG, order)
    u = B.function_space.create_trial_function(space)
    v = B.function_space.create_test_function(space)
    dx = B.mesh.volume_measure(mesh)
    return space, u, v, dx


def poisson(mesh, order, source, boundary_value, options=None):
    """Solve -laplace(u) = source with the given Dirichlet values on the boundary."""
    space, u, v, dx = forms(mesh, order)
    f = B.function_space.create_constant(source, mesh)
    a = B.form.integrate(B.form.inner(B.form.gradient(u), B.form.gradient(v)), dx)
    L = B.form.integrate(B.form.multiply(f, v), dx)
    bc = B.form.build_dirichlet(boundary_value, all_nodes, space)
    uh = B.function_space.create_function(space)
    result = B.solve.linear(a, L, [bc], uh, options)
    return result, uh


def max_error(uh, exact):
    return torch.max(torch.abs(uh.values - exact)).item()


def dense(matrix):
    return matrix.to_dense()


# endregion


def test_tensor_conversion_uses_torch_tensors():
    converted = B.from_numpy(np.array([1.0, 2.0]))

    assert B.comp is TorchBackend
    assert converted.dtype == torch.float32
    np.testing.assert_array_equal(B.to_numpy(converted), [1.0, 2.0])


# region Function spaces
@pytest.mark.parametrize(
    ("function_type", "order", "message"),
    [
        ("Vector", 1, "scalar continuous Lagrange"),
        ("Lagrange", 11, "orders 1 through 10"),
    ],
)
def test_unsupported_function_spaces_raise(function_type, order, message):
    mesh = SimpleNamespace(
        points=torch.zeros((3, 2)),
        cells={"triangle": torch.tensor([[0, 1, 2]])},
    )

    with pytest.raises(NotImplementedError, match=message):
        B.function_space.create_function_space(mesh, function_type, order)


def test_space_mapping_supports_cg_and_rejects_dg():
    assert B.function_space.function_space_names[CG] == "continuous_lagrange"
    assert FunctionSpaceType.DG not in B.function_space.function_space_names

    with pytest.raises(NotImplementedError, match="DG function-space family"):
        B.function_space.create_function_space(p1_mesh(2), FunctionSpaceType.DG, 1)


def test_space_order_must_match_the_mesh_elements():
    with pytest.raises(NotImplementedError, match="needs a mesh with order-2 elements"):
        B.function_space.create_function_space(p1_mesh(2), CG, 2)
    with pytest.raises(NotImplementedError, match="needs a mesh with order-1 elements"):
        B.function_space.create_function_space(p2_mesh(1), CG, 1)


def test_load_mesh_reads_flat_meshes_and_rejects_embedded_ones(tmp_path):
    flat = meshio.Mesh(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        [("triangle", [[0, 1, 2]])],
    )
    tilted = meshio.Mesh(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]),
        [("triangle", [[0, 1, 2]])],
    )
    meshio.write(tmp_path / "flat.vtk", flat)
    meshio.write(tmp_path / "tilted.vtk", tilted)

    mesh = B.mesh.load_mesh(tmp_path / "flat.vtk")
    assert tuple(B.mesh.get_mesh_coordinates(mesh).shape) == (3, 2)
    with pytest.raises(NotImplementedError, match="embedded"):
        B.mesh.load_mesh(tmp_path / "tilted.vtk")
    with pytest.raises(ValueError, match="XDMF"):
        B.mesh.load_mesh(tmp_path / "flat.vtk", "name")


XDMF_SQUARE = """<?xml version="1.0"?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="square" GridType="Uniform">
      <Topology TopologyType="Triangle" NumberOfElements="2">
        <DataItem Dimensions="2 3" NumberType="Int" Format="XML">0 1 2 0 2 3</DataItem>
      </Topology>
      <Geometry GeometryType="XY">
        <DataItem Dimensions="4 2" Format="XML">0 0 1 0 1 1 0 1</DataItem>
      </Geometry>
    </Grid>
  </Domain>
</Xdmf>
"""


def test_a_mesh_name_selects_the_grid_of_an_xdmf_file(tmp_path):
    # FEniCSx reads XDMF meshes by name; the name is checked here too.
    path = tmp_path / "square.xdmf"
    path.write_text(XDMF_SQUARE)
    with pytest.raises(ValueError, match="no mesh named 'disk'"):
        B.mesh.load_mesh(path, "disk")
    pytest.importorskip("h5py")  # meshio reads XDMF through h5py
    assert B.mesh.load_mesh(path, "square").n_points == 4


def test_nodal_values_are_validated():
    mesh = p1_mesh(2)
    space = B.function_space.create_function_space(mesh, CG, 1)
    function = B.function_space.create_function(space)

    with pytest.raises(ValueError, match="one value per mesh node"):
        B.function_space.set_function_dofs(function, [1.0, 2.0])
    with pytest.raises(ValueError, match="one value per mesh node"):
        B.function_space.create_constant(torch.ones(3, 3), mesh)


def test_set_function_dofs_copies_the_values():
    mesh = p1_mesh(2)
    space = B.function_space.create_function_space(mesh, CG, 1)
    function = B.function_space.create_function(space)
    values = torch.ones(mesh.n_points, dtype=mesh.points.dtype)

    B.function_space.set_function_dofs(function, values)
    values += 1.0

    assert torch.all(B.function_space.get_function_dofs(function) == 1.0)


def test_p2_vertex_values_skip_the_edge_nodes():
    mesh = p2_mesh(2)
    space = B.function_space.create_function_space(mesh, CG, 2)
    function = B.function_space.create_function(space)
    B.function_space.set_function_dofs(function, mesh.points[:, 0])

    vertices = B.function_space.get_function_on_mesh_vertices(function, mesh)

    assert tuple(vertices.shape) == (9,)
    assert vertices.sum().item() == pytest.approx(3 * (0.0 + 0.5 + 1.0))
    with pytest.raises(NotImplementedError, match="P1 simplex"):
        B.function_space.get_function_value(function, [0.5, 0.5])


def test_p1_function_evaluation_interpolates_inside_mesh():
    mesh = p1_mesh(4)
    space = B.function_space.create_function_space(mesh, CG, 1)
    function = B.function_space.create_function(space)
    x, y = mesh.points.T
    B.function_space.set_function_dofs(function, 2.0 * x - 3.0 * y + 1.0)

    values = B.function_space.get_function_value(
        function, np.array([[0.25, 0.25], [0.75, 0.1], [0.5, 0.5]])
    )

    expected = torch.tensor([0.75, 2.2, 0.5], dtype=values.dtype)
    assert torch.allclose(values[:, 0], expected)


def test_p1_function_evaluation_rejects_points_outside_mesh():
    mesh = p1_mesh(2)
    space = B.function_space.create_function_space(mesh, CG, 1)
    function = B.function_space.create_function(space)

    with pytest.raises(ValueError, match="outside the mesh"):
        B.function_space.get_function_value(function, [[0.5, 0.5], [2.0, 2.0]])
    with pytest.raises(ValueError, match="shape"):
        B.function_space.get_function_value(function, [0.5, 0.5, 0.5])


def tetrahedron():
    qewton_mesh = MeshGeometry(
        Variable("x", 3),
        QewtonMesh(
            vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            cells=[[0, 1, 2, 3]],
        ),
    )
    mesh, _, _ = B.mesh.create_mesh(qewton_mesh, resolution=1)
    return mesh


def test_p1_function_evaluation_interpolates_in_tetrahedra():
    mesh = tetrahedron()
    space = B.function_space.create_function_space(mesh, CG, 1)
    function = B.function_space.create_function(space)
    x, y, z = mesh.points.T
    B.function_space.set_function_dofs(function, x + 2.0 * y - z + 3.0)

    values = B.function_space.get_function_value(
        function, np.array([[0.1, 0.2, 0.3], [0.25, 0.25, 0.25]])
    )

    assert torch.allclose(values[:, 0], torch.tensor([3.2, 3.5], dtype=values.dtype))


def test_stiffness_of_a_tetrahedron():
    mesh = tetrahedron()
    space = B.function_space.create_function_space(mesh, CG, 1)
    stiffness = B.form.assemble(
        B.form.integrate(
            B.form.inner(
                B.form.gradient(B.function_space.create_trial_function(space)),
                B.form.gradient(B.function_space.create_test_function(space)),
            ),
            B.mesh.volume_measure(mesh),
        )
    )
    assert tuple(stiffness.shape) == (4, 4)
    # Constants are in the kernel of a stiffness matrix.
    assert torch.allclose(
        stiffness @ torch.ones(4, dtype=mesh.points.dtype),
        torch.zeros(4, dtype=mesh.points.dtype),
        atol=1e-12,
    )


# endregion


# region Solving
def test_p1_reproduces_a_linear_solution():
    mesh = p1_mesh()
    x, y = mesh.points.T

    result, uh = poisson(mesh, 1, 0.0, lambda p: 1 + 2 * p[0] + 3 * p[1])

    assert result.converged
    assert max_error(uh, 1 + 2 * x + 3 * y) < 1e-10


def test_p2_reproduces_a_quadratic_solution():
    mesh = p2_mesh()
    x, y = mesh.points.T

    result, uh = poisson(mesh, 2, -6.0, lambda p: 1 + p[0] ** 2 + 2 * p[1] ** 2)

    assert result.converged
    assert max_error(uh, 1 + x**2 + 2 * y**2) < 1e-9


@pytest.mark.parametrize("nested", [False, True])
def test_a_nodal_diffusion_coefficient_is_used(nested):
    mesh = p1_mesh()
    x = mesh.points[:, 0]
    space, u, v, dx = forms(mesh)
    kappa = B.function_space.create_function(space)
    B.function_space.set_function_dofs(kappa, 1 + x)
    f = B.function_space.create_constant(-1.0, mesh)
    grad_u, grad_v = B.form.gradient(u), B.form.gradient(v)
    integrand = (
        B.form.inner(B.form.multiply(kappa, grad_u), grad_v)
        if nested
        else B.form.multiply(kappa, B.form.inner(grad_u, grad_v))
    )
    bc = B.form.build_dirichlet(lambda p: p[0], all_nodes, space)
    uh = B.function_space.create_function(space)

    result = B.solve.linear(
        B.form.integrate(integrand, dx),
        B.form.integrate(B.form.multiply(f, v), dx),
        [bc],
        uh,
    )

    # -div((1 + x) grad u) = -1 is solved exactly by u = x.
    assert result.converged
    assert max_error(uh, x) < 1e-10


def test_reaction_terms_are_added_to_the_operator():
    mesh = p1_mesh(4)
    space, u, v, dx = forms(mesh)
    stiffness = B.form.integrate(B.form.inner(B.form.gradient(u), B.form.gradient(v)), dx)
    mass = B.form.integrate(B.form.multiply(u, v), dx)
    K, M = dense(B.form.assemble(stiffness)), dense(B.form.assemble(mass))

    def assembled(integrand):
        return dense(B.form.assemble(B.form.integrate(integrand, dx)))

    grad_form = B.form.inner(B.form.gradient(u), B.form.gradient(v))
    mass_form = B.form.multiply(u, v)
    assert M.sum().item() == pytest.approx(1.0)
    assert torch.allclose(dense(B.form.assemble(mass)), assembled(B.form.inner(u, v)))
    assert torch.allclose(assembled(B.form.add(grad_form, mass_form)), K + M)
    assert torch.allclose(assembled(B.form.subtract(grad_form, mass_form)), K - M)
    assert torch.allclose(assembled(B.form.negate(grad_form)), -K)
    assert torch.allclose(assembled(B.form.multiply(2.0, grad_form)), 2 * K)
    assert torch.allclose(assembled(B.form.divide(grad_form, 4.0)), K / 4)


def test_nodal_coefficients_scale_mass_and_load_terms():
    mesh = p1_mesh(4)
    space, u, v, dx = forms(mesh)
    x = mesh.points[:, 0]
    weight = B.function_space.create_function(space)
    B.function_space.set_function_dofs(weight, x)

    def assemble(integrand):
        return B.form.assemble(B.form.integrate(integrand, dx))

    mass = dense(assemble(B.form.multiply(u, v)))
    scaled = assemble(B.form.multiply(weight, B.form.multiply(u, v)))
    assert dense(scaled).sum().item() == pytest.approx(0.5)  # integral of x

    # Coefficient expressions are evaluated at the nodes.
    shifted = B.form.add(weight, 1.0)
    squared = B.form.power(weight, 2.0)
    assert torch.allclose(assemble(B.form.multiply(shifted, v)), mass @ (x + 1))
    assert torch.allclose(assemble(B.form.multiply(v, squared)), mass @ x**2)
    assert torch.allclose(
        assemble(B.form.subtract(B.form.multiply(weight, v), B.form.multiply(weight, v))),
        torch.zeros_like(x),
    )


def test_forms_that_cannot_be_lowered_raise():
    mesh = p1_mesh(2)
    space, u, v, dx = forms(mesh)
    f = B.function_space.create_constant(1.0, mesh)
    curl = B.form.inner(B.form.rotation(u), B.form.rotation(v))
    boundary_load = B.form.integrate(B.form.multiply(f, v), B.mesh.boundary_measure(mesh))
    mixed = B.form.add(B.form.multiply(u, v), B.form.multiply(f, v))

    with pytest.raises(NotImplementedError, match="rotation|inner"):
        B.form.assemble(B.form.integrate(curl, dx))
    with pytest.raises(NotImplementedError, match="boundary measure"):
        B.form.assemble(boundary_load)
    with pytest.raises(NotImplementedError, match="bare test or trial"):
        B.form.assemble(B.form.integrate(v, dx))
    with pytest.raises(ValueError, match="cannot mix"):
        B.form.assemble(B.form.integrate(mixed, dx))
    with pytest.raises(NotImplementedError):
        B.form.time_derivative(u, 1)


def test_objects_of_other_meshes_are_rejected():
    mesh, other = p1_mesh(2), p1_mesh(2)
    space, u, v, dx = forms(mesh)
    foreign = B.function_space.create_constant(1.0, other)

    with pytest.raises(ValueError, match="same mesh"):
        B.form.assemble(B.form.integrate(B.form.multiply(foreign, v), dx))
    with pytest.raises(ValueError, match="same mesh"):
        B.form.assemble(
            B.form.integrate(B.form.multiply(u, v), B.mesh.volume_measure(other))
        )


def test_solver_handles_validate_the_forms():
    mesh = p1_mesh(2)
    space, u, v, dx = forms(mesh)
    stiffness = B.form.integrate(B.form.inner(B.form.gradient(u), B.form.gradient(v)), dx)
    load = B.form.integrate(
        B.form.multiply(B.function_space.create_constant(1.0, mesh), v), dx
    )
    uh = B.function_space.create_function(space)
    options = LinearSolverOptions()

    with pytest.raises(ValueError, match="trial function"):
        B.solve.create_linear_solver(load, load, [], uh, options)
    with pytest.raises(ValueError, match="must not contain a trial"):
        B.solve.create_linear_solver(stiffness, stiffness, [], uh, options)
    with pytest.raises(NotImplementedError):
        B.solve.create_nonlinear_solver(stiffness, uh, [], None, None)
    with pytest.raises(TypeError):
        B.solve.solve(object())


@pytest.mark.parametrize("method", ["cg", "gmres"])
def test_iterative_solvers_reach_the_direct_solution(method):
    mesh = p1_mesh()
    x, y = mesh.points.T
    options = LinearSolverOptions(kind="iterative", method=method, rtol=1e-10)

    result, uh = poisson(mesh, 1, 0.0, lambda p: 1 + 2 * p[0] + 3 * p[1], options)

    assert result.converged
    assert max_error(uh, 1 + 2 * x + 3 * y) < 1e-6


CPU = torch.device("cpu")


def test_solver_plans():
    plan = B.solve.plan

    assert plan(LinearSolverOptions(), CPU) == SolverPlan(iterative=False, factorize=True)
    assert plan(
        LinearSolverOptions(kind="iterative", rtol=1e-6, atol=1e-9, max_iter=7), CPU
    ) == SolverPlan(
        iterative=True,
        arguments={"backend": "pytorch", "method": "gmres", "maxiter": 7},
    )
    custom = plan(
        LinearSolverOptions(
            kind="iterative", method="cg", backend_options={"method": "bicgstab"}
        ),
        CPU,
    )
    assert custom.arguments["method"] == "bicgstab"
    scipy = plan(
        LinearSolverOptions(kind="iterative", backend_options={"backend": "scipy"}), CPU
    )
    assert scipy.arguments["backend"] == "scipy"
    assert plan(LinearSolverOptions(preconditioner="none"), CPU).factorize


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        (LinearSolverOptions(preconditioner="ilu"), NotImplementedError, "precondition"),
        (LinearSolverOptions(kind="iterative", method="lu"), ValueError, "no method"),
        (LinearSolverOptions(method="bogus"), ValueError, "Unknown direct method"),
        (LinearSolverOptions(kind="eigen"), ValueError, "Unknown kind"),
    ],
)
def test_solver_plans_reject_what_they_cannot_do(options, error, message):
    with pytest.raises(error, match=message):
        B.solve.plan(options, CPU)


def test_cholesky_needs_cudss():
    from torch_sla import backends  # pylint: disable=import-outside-toplevel

    if backends.is_cudss_available():
        pytest.skip("cuDSS is available here")
    with pytest.raises(ValueError, match="cudss"):
        B.solve.plan(LinearSolverOptions(method="cholesky"), CPU)


def test_the_default_iterative_options_converge():
    mesh = p1_mesh()
    x, y = mesh.points.T
    options = LinearSolverOptions(kind="iterative")

    result, uh = poisson(mesh, 1, 0.0, lambda p: 1 + 2 * p[0] + 3 * p[1], options)

    assert result.converged
    assert result.residual_norm <= result.info["tolerance"]
    assert result.info["backend"] == "pytorch"
    assert max_error(uh, 1 + 2 * x + 3 * y) < 1e-3


def test_the_relative_tolerance_is_honoured():
    mesh = p1_mesh(12)

    def residual(rtol):
        options = LinearSolverOptions(kind="iterative", method="cg", rtol=rtol, atol=0.0)
        result, _ = poisson(mesh, 1, 1.0, 0.0, options)
        assert result.converged
        return result.residual_norm, result.info["tolerance"]

    loose, loose_tolerance = residual(1e-2)
    tight, tight_tolerance = residual(1e-9)
    assert tight_tolerance == pytest.approx(loose_tolerance * 1e-7)
    assert tight <= tight_tolerance < loose
    assert loose <= loose_tolerance


def test_an_iterative_solve_that_stops_early_is_not_converged():
    mesh = p1_mesh(12)
    options = LinearSolverOptions(kind="iterative", method="cg", rtol=1e-12, max_iter=1)

    result, _ = poisson(mesh, 1, 1.0, 0.0, options)

    assert not result.converged
    assert result.residual_norm > result.info["tolerance"]


def test_a_direct_solve_in_single_precision_converges():
    points, triangles = square_triangles(6)
    mesh = tensormesh.Mesh(
        meshio.Mesh(points.astype(np.float32), [("triangle", triangles)])
    )
    assert mesh.points.dtype == torch.float32

    result, uh = poisson(mesh, 1, 0.0, lambda p: 1 + 2 * p[0] + 3 * p[1])

    x, y = mesh.points.T
    assert result.converged
    assert max_error(uh, 1 + 2 * x + 3 * y) < 1e-5


def test_the_operator_is_reused_when_only_the_source_changes():
    mesh = p1_mesh()
    space, u, v, dx = forms(mesh)
    source = B.function_space.create_constant(1.0, mesh)
    a = B.form.integrate(B.form.inner(B.form.gradient(u), B.form.gradient(v)), dx)
    L = B.form.integrate(B.form.multiply(source, v), dx)
    bc = B.form.build_dirichlet(0.0, all_nodes, space)
    uh = B.function_space.create_function(space)
    handle = B.solve.create_linear_solver(a, L, [bc], uh, LinearSolverOptions())

    first = B.solve.solve(handle, reassemble_operator=False)
    operator, factors, condensed = handle.operator, handle.factorization, handle.condensed
    reference = uh.values.clone()
    B.function_space.set_constant_value(source, 2.0)
    second = B.solve.solve(handle, reassemble_operator=False)

    assert first.converged and second.converged
    # The operator, its condensed form and its LU factors are all reused.
    assert handle.operator is operator and handle.condensed is condensed
    assert factors is not None and handle.factorization is factors
    assert torch.allclose(uh.values, 2.0 * reference, rtol=1e-10, atol=1e-10)


def test_reassembling_picks_up_a_changed_coefficient_of_the_operator():
    mesh = p1_mesh()
    x = mesh.points[:, 0]
    space, u, v, dx = forms(mesh)
    kappa = B.function_space.create_constant(1.0, mesh)
    a = B.form.integrate(
        B.form.multiply(kappa, B.form.inner(B.form.gradient(u), B.form.gradient(v))), dx
    )
    source = B.function_space.create_constant(-1.0, mesh)
    L = B.form.integrate(B.form.multiply(source, v), dx)
    bc = B.form.build_dirichlet(lambda p: p[0] ** 2 / 2, all_nodes, space)
    uh = B.function_space.create_function(space)
    handle = B.solve.create_linear_solver(a, L, [bc], uh, LinearSolverOptions())

    B.solve.solve(handle)
    first = handle.factorization
    # Reassembling with κ = 2 makes new factors; with f = -2 as well,
    # -div(2 grad u) = -2 is solved by u = x²/2, the boundary data.
    B.function_space.set_constant_value(kappa, 2.0)
    B.solve.solve(handle, reassemble_operator=True)

    assert handle.factorization is not first
    B.function_space.set_constant_value(source, -2.0)
    B.solve.solve(handle, reassemble_operator=False)
    assert max_error(uh, x**2 / 2) < 1e-2


def test_solving_writes_into_the_function_in_place():
    mesh = p1_mesh()
    space = B.function_space.create_function_space(mesh, CG, 1)
    uh = B.function_space.create_function(space)
    dofs = B.function_space.get_function_dofs(uh)

    poisson_into(mesh, uh, 1.0)

    assert dofs is B.function_space.get_function_dofs(uh)
    assert dofs.max() > 0


def poisson_into(mesh, uh, source):
    space = uh.function_space
    _, u, v, dx = forms(mesh)
    f = B.function_space.create_constant(source, mesh)
    a = B.form.integrate(B.form.inner(B.form.gradient(u), B.form.gradient(v)), dx)
    L = B.form.integrate(B.form.multiply(f, v), dx)
    bc = B.form.build_dirichlet(0.0, all_nodes, space)
    return B.solve.linear(a, L, [bc], uh)


def test_constants_keep_their_own_values():
    mesh = p1_mesh(2)
    values = torch.ones(mesh.n_points, dtype=mesh.points.dtype)
    constant = B.function_space.create_constant(values, mesh)
    values += 1.0
    assert torch.all(constant.values == 1.0)

    own = constant.values
    B.function_space.set_constant_value(constant, values)
    values += 1.0
    assert constant.values is own
    assert torch.all(constant.values == 2.0)


def test_dirichlet_functions_are_read_when_solving():
    mesh = p1_mesh()
    x = mesh.points[:, 0]
    space, u, v, dx = forms(mesh)
    boundary_function = B.function_space.create_function(space)
    B.function_space.set_function_dofs(boundary_function, x)
    a = B.form.integrate(B.form.inner(B.form.gradient(u), B.form.gradient(v)), dx)
    L = B.form.integrate(
        B.form.multiply(B.function_space.create_constant(0.0, mesh), v), dx
    )
    bc = B.form.build_dirichlet(boundary_function, all_nodes, space)
    uh = B.function_space.create_function(space)
    handle = B.solve.create_linear_solver(a, L, [bc], uh, LinearSolverOptions())

    B.solve.solve(handle)
    assert max_error(uh, x) < 1e-10
    B.function_space.set_function_dofs(boundary_function, 2 * x)
    B.solve.solve(handle, reassemble_operator=False)
    assert max_error(uh, 2 * x) < 1e-10


def test_poisson_problem_on_a_qewton_mesh_geometry():
    qewton_mesh = MeshGeometry(
        Variable("x", 2),
        QewtonMesh(
            vertices=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]],
            cells=[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        ),
    )
    mesh, cell_tags, facet_tags = B.mesh.create_mesh(qewton_mesh, resolution=1)

    result, uh = poisson(mesh, 1, 1.0, 0.0)

    assert result.converged and cell_tags is None and facet_tags is None
    assert torch.all(uh.values[mesh.boundary_mask] == 0.0)
    assert uh.values.max() > 0
    assert B.mesh.get_mesh_elements(mesh).shape == (4, 3)


# endregion


# region Boundary conditions
def test_dirichlet_selections():
    mesh = p1_mesh(4)
    space = B.function_space.create_function_space(mesh, CG, 1)

    def mask_of(selection):
        return B.form.build_dirichlet(0.0, selection, space).mask

    # A marker selects boundary nodes, as FEniCSx's markers select boundary facets.
    assert torch.equal(mask_of(all_nodes), mesh.boundary_mask)
    assert mask_of(lambda p: p[0] < 1e-12).sum() == 5
    # A boolean mask constrains exactly its nodes, interior ones too.
    pinned = torch.zeros(mesh.n_points, dtype=torch.bool)
    pinned[(~mesh.boundary_mask).nonzero()[0]] = True
    assert torch.equal(mask_of(pinned), pinned)
    # The point and side sets of a tensormesh.Mesh select by name.
    corners = torch.tensor([0, 4])
    mesh.register_point_set("corners", corners)
    assert mask_of("corners").nonzero().flatten().tolist() == corners.tolist()
    with pytest.raises(ValueError, match="no side set or point set"):
        mask_of("inlet")


@pytest.mark.parametrize(
    "selection",
    [
        lambda p: p[0],
        torch.ones(3, dtype=torch.bool),
        np.array([0.5]),
        np.array([0, 1]),  # facet indices for FEniCSx
    ],
)
def test_invalid_dirichlet_selections_raise(selection):
    mesh = p1_mesh(4)
    space = B.function_space.create_function_space(mesh, CG, 1)

    with pytest.raises(ValueError):
        B.form.build_dirichlet(0.0, selection, space)


def test_dirichlet_values_are_validated():
    mesh = p1_mesh(2)
    space = B.function_space.create_function_space(mesh, CG, 1)
    foreign = B.function_space.create_constant(1.0, p1_mesh(2))

    with pytest.raises(ValueError, match="one value per mesh node"):
        B.form.build_dirichlet([1.0, 2.0], all_nodes, space)
    with pytest.raises(ValueError, match="same mesh"):
        B.form.build_dirichlet(foreign, all_nodes, space)


# endregion


# region Devices
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is not available"
            ),
        ),
    ],
)
def test_everything_stays_on_the_device_of_the_mesh(device):
    mesh = p1_mesh(4).to(device)
    space = B.function_space.create_function_space(mesh, CG, 1)
    bc = B.form.build_dirichlet(lambda p: 1 + p[0], all_nodes, space)

    result, uh = poisson(mesh, 1, 1.0, 0.0)
    value = B.function_space.get_function_value(
        uh, torch.tensor([[0.5, 0.5]], device=device)
    )

    assert bc.mask.device == mesh.points.device == bc.value.device
    assert uh.values.device == mesh.points.device == value.device
    assert result.converged


# endregion


# region Construction and options
def test_space_families_and_orders():
    names = B.function_space.backend_function_space_name
    assert names("Lagrange") == names(CG) == "continuous_lagrange"
    space = B.function_space.create_function_space(p1_mesh(2), "P", np.int64(1))
    assert space.order == 1
    with pytest.raises(TypeError, match="integer"):
        B.function_space.create_function_space(p1_mesh(2), CG, 1.0)


def test_p1_vertex_values_are_all_values():
    mesh = p1_mesh(2)
    space = B.function_space.create_function_space(mesh, CG, 1)
    function = B.function_space.create_function(space)
    B.function_space.set_function_dofs(function, mesh.points[:, 0])

    vertices = B.function_space.get_function_on_mesh_vertices(function, mesh)

    assert torch.equal(vertices, mesh.points[:, 0])


def test_geometries_with_markers_are_refused():
    geometry = MeshGeometry(
        Variable("x", 2),
        QewtonMesh(
            vertices=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            cells=[[0, 1, 2]],
            cell_markers=[7],
        ),
    )
    with pytest.raises(NotImplementedError, match="cell markers"):
        B.mesh.create_mesh(geometry, resolution=1)


@pytest.mark.parametrize(
    "measure", ["volume_measure", "boundary_measure", "interface_measure"]
)
def test_marked_measures_are_refused(measure):
    with pytest.raises(NotImplementedError, match="Marked"):
        getattr(B.mesh, measure)(p1_mesh(2), subdomain_marker=1)


# endregion


# region Dependencies
SOURCE = Path(__file__).resolve().parents[2] / "src"


def run_python(code, *paths):
    """Run `code` in a fresh interpreter with `paths` ahead of the sys.path."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [*map(str, paths), str(SOURCE), environment.get("PYTHONPATH", "")]
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_importing_the_backends_does_not_import_tensormesh():
    found = run_python("import sys, qewton.backends; print('tensormesh' in sys.modules)")
    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == "False"


def test_a_foreign_tensormesh_module_is_reported(tmp_path):
    # An unrelated distribution 'tensormesh' (an API client) installs a module of
    # the same name; the backend says so instead of failing on a missing attribute.
    fake = tmp_path / "tensormesh"
    fake.mkdir()
    (fake / "__init__.py").write_text("class Tensormesh: pass\n")
    found = run_python(
        "from qewton.backends import TensorMeshBackend",
        tmp_path,
    )
    assert found.returncode != 0
    assert "is not the FEM library 'tensormesh-fem'" in found.stderr


# endregion
