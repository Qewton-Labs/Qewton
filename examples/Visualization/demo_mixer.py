import qewton
import numpy as np
import sys
import qewton.visualization as viz
from load_mixer_data import load_data, load_all_data

# Variables
X2 = qewton.Variable("x", 2)
V = qewton.Variable("velocity", 2)
P = qewton.Variable("pressure", 1)
T = qewton.Variable("temperature", 1)
VO = qewton.Variable("vorticity", 1)
Time = qewton.Variable("time", 1)

# Mixer data set
single_time_step = False
# path = "examples/Visualization/mixer_results"
path = "examples/Visualization/mixer_results_large"

if single_time_step:
    mesh, d = load_data(path)
    mesh_geo = qewton.geometries.MeshGeometry(variable=X2, mesh=mesh)
    data = np.concat(
        (d["p"][..., None], d["T"][..., None], d["vort"][..., None], d["v"]),
        axis=-1,
    )
    geometry = qewton.GeometryAxes(mesh_geo)
    fields = qewton.FeatureAxes(P * (T * (VO * V)))
    dc = qewton.DataConfiguration(geometry, fields)
    time_values = None
else:
    meshes, data = load_all_data(path, num=None)

    timestep = 0.05
    time_values = timestep * np.arange(len(meshes))
    d = {k: np.concat(tuple(d[k][None, :] for d in data)) for k in data[0]}
    # mesh_geo = qewton.geometries.MeshGeometry(variable=X2, mesh=meshes[0])
    mesh_geo = [qewton.geometries.MeshGeometry(variable=X2, mesh=m) for m in meshes]
    data = np.concat(
        (d["p"][..., None], d["T"][..., None], d["vort"][..., None], d["v"]),
        axis=-1,
    )
    # time = qewton.BatchAxes(Time)
    time = qewton.BatchAxes(len(meshes))
    geometry = qewton.GeometryAxes(mesh_geo[0])
    fields = qewton.FeatureAxes(P * (T * (VO * V)))
    dc = qewton.DataConfiguration(time, geometry, fields)
    dc.shape

title = "Rotating Mixer"
port = 8081
color_presets = {
    "velocity": "Blues",
    "pressure": "Cool/Warm",
    "vorticity": "Cool/Warm",
    "temperature": "Heat (Reds)",
}
app = viz.TrameApplication.createMesh(
    dc,
    data,
    mesh=mesh_geo,
    time_values=time_values,
    title=title,
    color_presets=color_presets,
)
app.server.start(port)
sys.exit(0)
