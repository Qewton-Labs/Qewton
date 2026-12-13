import qewton
import numpy as np
import sys
import qewton.visualization as viz

# Variables
X = qewton.Variable("x", 3)
U = qewton.Variable("velocity", 3)  # velocity is vector valued
P = qewton.Variable("pressure", 1)  # pressure is scalar
S = qewton.Variable("scalar_field", 1)

# Geometry
mesh_geo = qewton.geometries.MeshGeometry.load_mesh(
    variable=X, file_path="examples/PINN/data/stokes_pipe/u_pipe.msh"
)

# FEM reference
fem_velocity = np.load("examples/PINN/data/stokes_pipe/velocity.npy")
fem_pressure = np.load("examples/PINN/data/stokes_pipe/pressure.npy")

# Dummy scalar variable
vertices = mesh_geo.mesh.vertices.numpy()
field = (np.sin(vertices[:, 0]) * np.cos(vertices[:, 1]) + 10 * vertices[:, 2])[:, None]


# Trame VTK figure 3D
data = np.concat((field, fem_velocity, fem_pressure), axis=1)
scalar_fields = {
    "scalar_field": field,
    "pressure": fem_pressure,
    "s_velocity": np.linalg.norm(fem_velocity, axis=1)[:, None],
    "s_velocity_X": fem_velocity[:, 0:1],
    "s_velocity_Y": fem_velocity[:, 1:2],
    "s_velocity_Z": fem_velocity[:, 2:3],
}
vector_fields = {"velocity": fem_velocity}
geometry = qewton.GeometryAxes(mesh_geo)
fields = qewton.FeatureAxes(S * U * P)
dc = qewton.DataConfiguration(geometry, fields)
title = "Flow in Pipe"
app = viz.TrameApplication.createMesh(dc, data, title=title)
app.server.start()
sys.exit(0)
