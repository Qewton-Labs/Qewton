#!/usr/bin/env python3
"""
Loads data from the mixer demo, adjusted from mixer_ui.py
"""

import os
import numpy as np
from collections import defaultdict


def read_vtk(fname):
    with open(fname) as f:
        L = f.read().split("\n")
    i = 0
    out = {}
    while i < len(L):
        w = L[i].split()
        if not w:
            i += 1
            continue
        if w[0] == "POINTS":
            n = int(w[1])
            a = np.array(" ".join(L[i + 1 : i + 1 + n]).split(), dtype=float)
            out["xy"] = a.reshape(n, 3)[:, :2]
            i += n + 1
        elif w[0] == "CELLS":
            nc = int(w[1])
            a = np.array(" ".join(L[i + 1 : i + 1 + nc]).split(), dtype=np.int64)
            out["cells"] = a.reshape(nc, 5)[:, 1:]
            i += nc + 1
        elif w[0] == "SCALARS" and w[1] in ("u000", "u003"):
            # u000: pressure, u003: temperature (u001, u002 = VECTORS v)
            n = len(out["xy"])
            a = np.array(" ".join(L[i + 2 : i + 2 + n]).split(), dtype=float)
            out["p" if w[1] == "u000" else "T"] = a
            i += n + 2
        elif w[0] == "VECTORS":
            n = len(out["xy"])
            a = np.array(" ".join(L[i + 1 : i + 1 + n]).split(), dtype=float)
            out["v"] = a.reshape(n, 3)[:, :2]
            i += n + 1
        else:
            i += 1
    return out


def vorticity(xy, cells, v):
    """node vorticity: circulation / area per cell, area-weighted to nodes"""
    X = xy[cells]  # (nc,4,2)
    V = v[cells]
    Xn = np.roll(X, -1, axis=1)
    Vn = np.roll(V, -1, axis=1)
    dl = Xn - X
    circ = np.sum(0.5 * (V + Vn) * dl, axis=(1, 2))
    area = 0.5 * np.sum(X[:, :, 0] * Xn[:, :, 1] - Xn[:, :, 0] * X[:, :, 1], axis=1)
    wc = circ / area
    aw = np.abs(area)
    num = np.zeros(len(xy))
    den = np.zeros(len(xy))
    for j in range(4):
        np.add.at(num, cells[:, j], wc * aw)
        np.add.at(den, cells[:, j], aw)
    return num / np.maximum(den, 1e-300)


def frame_files(results_path):
    try:
        fs = [
            os.path.join(results_path, f)
            for f in os.listdir(results_path)
            if f.startswith("u.") and f.endswith(".vtk")
        ]
    except FileNotFoundError:
        return []
    return sorted(fs)


def get_frame(filename):
    d = read_vtk(filename)
    d["speed"] = np.hypot(d["v"][:, 0], d["v"][:, 1])
    d["vort"] = vorticity(d["xy"], d["cells"], d["v"])
    return d


def split_quads(cells):
    assert cells.shape[-1] == 4
    N = cells.shape[0]
    nc = np.zeros((N * 2, 3), dtype=np.int64)
    for i in range(N):
        nc[2 * i, 0] = cells[i, 0]
        nc[2 * i, 1] = cells[i, 1]
        nc[2 * i, 2] = cells[i, 2]
        nc[2 * i + 1, 0] = cells[i, 0]
        nc[2 * i + 1, 1] = cells[i, 2]
        nc[2 * i + 1, 2] = cells[i, 3]
    return nc


def get_cell_facets(cells):
    N = cells.shape[1]
    f1 = cells[:, (0, 1)]
    f2 = cells[:, (0, 2)]
    f3 = cells[:, (1, 2)]
    facets = np.concat((f1, f2, f3), axis=0)
    return facets


def sorted_facet(facet):
    a, b = facet
    return (a, b) if a <= b else (b, a)


def get_boundary_facets(cells):
    facets = get_cell_facets(cells)
    count = defaultdict(int)
    for f in facets:
        count[sorted_facet(f)] += 1
    for f in facets:
        assert 1 <= count[sorted_facet(f)] <= 2
    boundaries = [tuple(f.tolist()) for f in facets if count[sorted_facet(f)] == 1]
    return boundaries


def small_angles_filter(facets, vert, vertices):
    if len(facets) <= 2:
        return facets
    fs = [(f[0], f[1]) if f[0] == vert else (f[1], f[0]) for f in facets]
    fvecs = [vertices[f[0]] - vertices[f[1]] for f in fs]
    vecs = [v / np.linalg.norm(v) for v in fvecs]
    mina = 10
    minij = None
    for i in range(len(vecs) - 1):
        for j in range(i + 1, len(vecs)):
            dp = np.dot(vecs[i], vecs[j])
            if dp < mina:
                mina = dp
                minij = (i, j)
    res = [facets[minij[0]], facets[minij[1]]]
    return res


def get_boundary_faces(cells, vertices, filterTs):
    facets = get_boundary_facets(cells)
    vertex_to_facet = defaultdict(list)
    for f in facets:
        for v in f:
            vertex_to_facet[v].append(f)
            # the mesh contains T-edges so some interior facets get wrongly detected
            # as boundary facets
            # assert len(vertex_to_facet[v]) <= 2

    boundaries = []
    if not filterTs:
        remaining = set(facets)
        processed_verts = set()
        while remaining:
            start_facet = remaining.pop()
            connected = set()
            remaining_verts = set(start_facet)
            while remaining_verts:
                vert = remaining_verts.pop()
                if vert in processed_verts:
                    continue
                processed_verts.add(vert)
                for f in vertex_to_facet[vert]:
                    connected.add(f)
                    for v in f:
                        if v not in processed_verts:
                            remaining_verts.add(v)
            if connected:
                boundaries.append(list(connected))
    else:
        remaining = set(facets)
        processed_facets = set()
        while remaining:
            start_facet = remaining.pop()
            connected = set()
            remaining_facets = set((start_facet,))
            while remaining_facets:
                facet = remaining_facets.pop()
                if facet in processed_facets:
                    continue
                processed_facets.add(facet)
                connected.add(facet)
                for v in facet:
                    other_facets = small_angles_filter(vertex_to_facet[v], v, vertices)
                    if facet not in other_facets:
                        continue
                    if other_facets[0] == facet:
                        remaining_facets.add(other_facets[1])
                    else:
                        remaining_facets.add(other_facets[0])
            if connected:
                boundaries.append(list(connected))
    return boundaries


def plot_mesh(vertices, cells):
    import matplotlib.pyplot as plt

    boundary = get_boundary_faces(cells, vertices, filterTs=False)
    boundary = sorted(boundary, key=lambda b: len(b), reverse=True)
    colors = ("r", "g", "b", "c", "m", "y", "k")
    for i, b in enumerate(boundary[:2]):
        for a, b in b:
            plt.plot(
                [vertices[a, 0], vertices[b, 0]],
                [vertices[a, 1], vertices[b, 1]],
                colors[i % len(colors)] + "-",
            )
    plt.show()


def make_mesh(vertices, cells, filterTs):
    import qewton

    cells = split_quads(cells)
    # plot_mesh(vertices, cells)
    marker_labels = {
        "Mixer surface": (1, 1),
        "Container boundary": (2, 1),
        "inside": (1, 2),
    }

    boundary = get_boundary_faces(cells, vertices, filterTs=filterTs)
    boundary = sorted(boundary, key=lambda b: len(b), reverse=True)
    faces = []
    face_markers = []
    for i, b in enumerate(boundary[0:2]):
        # b = b[:3]
        faces += b
        face_markers += [i + 1] * len(b)
    cell_markers = [1] * len(cells)

    return qewton.geometries.Mesh(
        vertices, cells, cell_markers, faces, face_markers, marker_labels
    )


def make_similar_mesh(vertices, cells, ref_mesh):
    import qewton

    cells = split_quads(cells)
    return qewton.geometries.Mesh(
        vertices,
        cells,
        ref_mesh.cell_markers,
        ref_mesh.faces,
        ref_mesh.face_markers,
        ref_mesh.marker_labels,
    )


def load_data(results_path, filterTs=True):
    files = frame_files(results_path)
    d = get_frame(files[-1])
    mesh = make_mesh(d["xy"], d["cells"], filterTs)
    return mesh, d


def load_all_data(results_path, filterTs=True, num=None):
    import time

    files = frame_files(results_path)
    if not files:
        raise RuntimeError("Data not found: " + results_path)
    meshes = []
    data = []
    # files = files[::20]
    for i, file in enumerate(files[:num]):
        d = get_frame(file)
        if i == 0:
            s = time.perf_counter()
            mesh = make_mesh(d["xy"], d["cells"], filterTs)
            e = time.perf_counter()
        else:
            s = time.perf_counter()
            mesh = make_similar_mesh(d["xy"], d["cells"], meshes[0])
            e = time.perf_counter()
        print(i, file, f"Elapsed: {e - s:.3f} seconds")
        meshes.append(mesh)
        data.append(d)
    return meshes, data


def test(results_path, filterTs=True):
    import qewton

    files = frame_files(results_path)
    d1 = get_frame(files[0])
    d2 = get_frame(files[1])
    mesh1 = make_mesh(d1["xy"], d1["cells"], filterTs)
    mesh2 = make_mesh(d2["xy"], d2["cells"], filterTs)
    v1, c1 = mesh1.vertices, mesh1.cells
    v2, c2 = mesh2.vertices, mesh2.cells
    assert v1.shape == v2.shape and c1.shape == c2.shape
    v = np.zeros((2, v1.shape[0], v1.shape[1]))
    c = np.zeros((2, c1.shape[0], c1.shape[1]))
    print(v.shape)
    print(c.shape)
    mesh = qewton.geometries.Mesh(v, c)
    X2 = qewton.Variable("x", 2)
    mesh_geo = qewton.geometries.MeshGeometry(variable=X2, mesh=mesh)
    pass


if __name__ == "__main__":
    path = "examples/Visualization/mixer_results"
    # d = load_data(path)
    # d = load_all_data(path)
    d = test(path)
