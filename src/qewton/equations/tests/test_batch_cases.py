"""Batch axes of data across problems, domains and kinds of data.

Each case gives the data of several varying functions and observations of the
unknowns, and checks the batch axes the analysis matches them with, the instances
they hold, and the errors it reports.
"""

# pylint: disable=invalid-name  # names mirror the notation: Omega, Gamma_D
import numpy as np
import pytest

from qewton.backends import NumPyBackend, TorchBackend
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes, Float64, GeometryAxes
from qewton.equations import (
    AnalysisContext,
    Discretization,
    Domain,
    Eq,
    FunctionData,
    FunctionSymbol,
    Problem,
    Range,
    Restrict,
    TaskError,
    TimeVariable,
    Variable,
    boundary_parts,
    div,
    domain,
    fixtures,
    grad,
    learn,
)
from qewton.equations.diagnostics import Severity
from qewton.geometries.base import PlaceholderGeometry, Structure
from qewton.geometries.discrete.grid_geometry import GridGeometry
from qewton.geometries.discrete.mesh import Mesh
from qewton.geometries.discrete.mesh_geometry import MeshGeometry
from qewton.geometries.discrete.point_cloud import PointCloud
from qewton.geometries.discrete.product_mesh_geometry import ProductDiscreteGeometry

x, t = Variable("x", dim=2), TimeVariable()


def square_mesh(n):
    """The unit square as a mesh of n × n nodes, row by row from the bottom, two
    triangles per square and its sides marked bottom, right, top and left."""
    ticks = np.linspace(0.0, 1.0, n)
    vertices = [[a, b] for b in ticks for a in ticks]

    def node(i, j):
        return j * n + i

    cells = []
    for j in range(n - 1):
        for i in range(n - 1):
            cells.append([node(i, j), node(i + 1, j), node(i + 1, j + 1)])
            cells.append([node(i, j), node(i + 1, j + 1), node(i, j + 1)])
    sides = {
        "bottom": [(node(i, 0), node(i + 1, 0)) for i in range(n - 1)],
        "right": [(node(n - 1, j), node(n - 1, j + 1)) for j in range(n - 1)],
        "top": [(node(i + 1, n - 1), node(i, n - 1)) for i in range(n - 1)],
        "left": [(node(0, j + 1), node(0, j)) for j in range(n - 1)],
    }
    faces, markers = [], []
    for marker, edges in enumerate(sides.values(), start=1):
        faces += [list(edge) for edge in edges]
        markers += [marker] * len(edges)
    labels = {side: (marker, 1) for marker, side in enumerate(sides, start=1)}
    mesh = Mesh(vertices, cells, faces=faces, face_markers=markers, marker_labels=labels)
    return MeshGeometry(x, mesh, name="Omega")


def cloud(n, seed=0):
    return PointCloud(x, np.random.default_rng(seed).random((n, 2)))


def times(n):
    return GridGeometry(t, np.linspace(0.0, 1.0, n)[:, None], name="I")


def configured(value, *axes, on=None):
    return FunctionData(value, on=on, config=DataConfiguration(*axes))


def random(*shape, seed=0):
    return np.random.default_rng(seed).random(shape)


def errors(task):
    ctx = AnalysisContext(task)
    return [d.message for d in ctx.diagnostics if d.severity is Severity.ERROR]


def layout(task, function):
    return AnalysisContext(task).sample_layouts[function]


def axis_names(found):
    return [str(axis.name) for axis in found.batch]


def named(problem, name):
    return next(s for s in problem.symbols() if s.variable.name == name)


MESH = square_mesh(5)
BOTTOM = PointCloud(x, np.c_[np.linspace(0.0, 1.0, 5), np.zeros(5)])


class TestInteriorAndBoundaryData:
    """-div(nu grad u) = f on a mesh, u = g on its bottom side: a source at the
    nodes of the mesh, data on a part of the boundary, and a coefficient."""

    Omega = domain(MESH)
    bottom = boundary_parts(Omega)[0]
    u = FunctionSymbol(Variable("u", dim=1), x)
    f = FunctionSymbol(Variable("f", dim=1), x)
    g = FunctionSymbol(Variable("g", dim=1), x)
    nu = FunctionSymbol(Variable("nu", dim=1), None)
    problem = Problem(
        (
            Eq(-div(nu * grad(u, x), x), f).on(Omega),
            Eq(Restrict(u, bottom), g).on(bottom),
        )
    )

    def task(self, unknown, f=4, g=3, nu=1.0, shared=False):
        """The task with `f` sources at the nodes of the mesh and `g` boundary
        data on the bottom side, each along its own BatchAxes unless `shared`."""
        self.Bf = BatchAxes(None)
        self.Bg = self.Bf if shared else BatchAxes(None)
        return self.problem.task(
            unknown=unknown,
            varying={
                self.f: configured(random(f, 25), self.Bf, GeometryAxes(MESH)),
                self.g: configured(random(g, 5, seed=1), self.Bg, GeometryAxes(BOTTOM)),
                **({self.nu: nu} if isinstance(nu, Range) else {}),
            },
            fixed={} if isinstance(nu, Range) else {self.nu: nu},
        )

    def observed(self, value, *batch, on=None, points=MESH):
        return {self.u: configured(value, *batch, GeometryAxes(points), on=on)}

    def test_observations_at_the_nodes_vary_along_source_and_boundary_data(self):
        task = self.task([self.u])
        task.set_data(
            self.u, self.observed(np.zeros((4, 3, 25)), self.Bf, self.Bg)[self.u]
        )
        found = layout(task, self.u)
        assert not errors(task)
        assert axis_names(found) == ["p_f", "p_g"] and found.count == 12
        assert found.placed and found.structure is Structure.MESH

    def test_observations_on_the_boundary_part(self):
        task = self.task([self.u])
        observations = configured(
            np.zeros((3, 4, 5)), self.Bg, self.Bf, GeometryAxes(BOTTOM), on=self.bottom
        )
        task.set_data(self.u, observations)
        found = layout(task, self.u)
        assert not errors(task)
        assert axis_names(found) == ["p_g", "p_f"] and found.on == self.bottom
        assert found.sizes == {(5,)}

    def test_interior_and_boundary_data_along_one_batch_axes(self):
        task = self.task({self.u: np.zeros((4, 25))}, g=4, shared=True)
        found = layout(task, self.u)
        assert not errors(task)
        assert axis_names(found) == ["p_f_g"]
        assert found.placed and found.where() == "the 25 mesh nodes of Omega"

    def test_observations_without_the_boundary_axis(self):
        task = self.task([self.u])
        task.set_data(self.u, self.observed(np.zeros((4, 25)), self.Bf)[self.u])
        assert any("depends on g (batch axis p_g)" in m for m in errors(task))

    def test_a_coefficient_given_by_a_range(self):
        task = self.task([self.u], nu=Range(0.1, 1.0))
        assert not errors(task)
        task.set_data(
            self.u, self.observed(np.zeros((4, 3, 25)), self.Bf, self.Bg)[self.u]
        )
        assert any(
            "depend on nu (batch axis p_nu), whose values are not given" in m
            for m in errors(task)
        )

    def test_a_coefficient_with_values_is_a_third_axis(self):
        task = self.task([self.u])
        Bnu = BatchAxes(None)
        task = self.problem.task(
            unknown={
                self.u: configured(
                    np.zeros((2, 3, 4, 25)), Bnu, self.Bg, self.Bf, GeometryAxes(MESH)
                )
            },
            varying={
                self.f: task.data[self.f],
                self.g: task.data[self.g],
                self.nu: configured(np.array([0.5, 1.0]), Bnu),
            },
        )
        found = layout(task, self.u)
        assert not errors(task)
        assert axis_names(found) == ["p_nu", "p_g", "p_f"]
        assert found.batch_shape == (2, 3, 4) and found.count == 24

    @pytest.mark.parametrize("stored", [("f", "g"), ("g", "f")])
    def test_an_instance_is_the_same_whatever_the_stored_order(self, stored):
        task = self.task([self.u])
        values = np.arange(4 * 3 * 25, dtype=float).reshape(4, 3, 25)
        tokens = {"f": self.Bf, "g": self.Bg}
        data = values if stored == ("f", "g") else values.transpose(1, 0, 2).copy()
        task.set_data(self.u, self.observed(data, *(tokens[n] for n in stored))[self.u])
        found = layout(task, self.u)
        index = {"f": 2, "g": 1}
        entry = tuple(index[name] for name in stored)
        assert np.array_equal(found.tensor(entry, NumPyBackend), values[2, 1][..., None])


class TestTimeDependent:
    def test_heat_initial_data_times_source_in_time(self):
        problem = fixtures.heat()
        w, w0, f = (named(problem, n) for n in ("w", "w0", "f"))
        Bw0, Bf = BatchAxes(None), BatchAxes(None)
        points = cloud(15)
        task = problem.task(
            unknown={
                w: configured(
                    np.zeros((4, 3, 7, 15)),
                    Bw0,
                    Bf,
                    GeometryAxes(times(7)),
                    GeometryAxes(points),
                )
            },
            varying={
                w0: configured(random(4, 15), Bw0, GeometryAxes(points)),
                f: configured(np.array([0.0, 1.0, 2.0]), Bf),
            },
        )
        found = layout(task, w)
        assert not errors(task)
        assert axis_names(found) == ["p_w0", "p_f"]
        assert found.sizes == {(15, 7)} and found.reading.axes.order == (1, 0)
        assert np.allclose(found.reading.axes[t].values(), np.linspace(0.0, 1.0, 7))

    def test_heat_with_a_source_given_by_a_range(self):
        problem = fixtures.heat()
        w, w0, f = (named(problem, n) for n in ("w", "w0", "f"))
        Bw0 = BatchAxes(None)
        points = cloud(15)
        task = problem.task(
            unknown={
                w: configured(
                    np.zeros((4, 7, 15)),
                    Bw0,
                    GeometryAxes(times(7)),
                    GeometryAxes(points),
                )
            },
            varying={
                w0: configured(random(4, 15), Bw0, GeometryAxes(points)),
                f: Range(0.0, 1.0),
            },
        )
        assert any("depend on f (batch axis p_f)" in m for m in errors(task))

    def test_advection_with_a_velocity_per_instance_and_inflow_data(self):
        problem = fixtures.advection()
        u, a, g, u0 = (named(problem, n) for n in ("u", "a", "g", "u0"))
        Ba, Bg = BatchAxes(None), BatchAxes(None)
        inflow = PointCloud(x, np.c_[np.zeros(6), np.linspace(0.0, 1.0, 6)])
        task = problem.task(
            unknown={
                u: configured(
                    np.zeros((3, 4, 7, 20)),
                    Ba,
                    Bg,
                    GeometryAxes(times(7)),
                    GeometryAxes(cloud(20)),
                )
            },
            varying={
                a: configured(random(3, 2), Ba, FeatureAxes(shape=(2,))),
                g: configured(
                    random(4, 6, 7), Bg, GeometryAxes(inflow), GeometryAxes(times(7))
                ),
            },
            fixed={u0: 0.0},
        )
        assert not errors(task)
        velocity = layout(task, a)
        assert velocity.discretization is Discretization.VALUES
        assert velocity.components == 2
        assert axis_names(layout(task, u)) == ["p_a", "p_g"]
        assert layout(task, g).sizes == {(6, 7)}

    def test_wave_initial_displacement_and_velocity_pair_up(self):
        problem = fixtures.wave()
        w, w0, w1, g, c, f = (named(problem, n) for n in ("w", "w0", "w1", "g", "c", "f"))
        B, Bg = BatchAxes(None), BatchAxes(None)
        points = cloud(12)
        task = problem.task(
            unknown={
                w: configured(
                    np.zeros((5, 2, 4, 12)),
                    B,
                    Bg,
                    GeometryAxes(times(4)),
                    GeometryAxes(points),
                )
            },
            varying={
                w0: configured(random(5, 12), B, GeometryAxes(points)),
                w1: configured(random(5, 12), B, GeometryAxes(points)),
                g: configured(
                    random(2, 8, 4), Bg, GeometryAxes(cloud(8)), GeometryAxes(times(4))
                ),
            },
            fixed={c: 1.0, f: 0.0},
        )
        assert not errors(task)
        assert task.batch_axes[w0] == task.batch_axes[w1]
        assert axis_names(layout(task, w)) == ["p_w0_w1", "p_g"]

    def test_a_product_geometry_of_time_and_points(self):
        problem = fixtures.heat()
        w, w0 = named(problem, "w"), named(problem, "w0")
        B = BatchAxes(None)
        points = cloud(9)
        task = problem.task(
            unknown={
                w: configured(
                    np.zeros((3, 5, 9)),
                    B,
                    GeometryAxes(ProductDiscreteGeometry([times(5), points])),
                )
            },
            varying={w0: configured(random(3, 9), B, GeometryAxes(points))},
            fixed={named(problem, "f"): 0.0},
        )
        found = layout(task, w)
        assert not errors(task)
        assert axis_names(found) == ["p_w0"] and found.sizes == {(9, 5)}


class TestSystems:
    def test_stokes_velocity_and_pressure_vary_with_the_force(self):
        problem = fixtures.stokes()
        u, p, f = (named(problem, n) for n in ("u", "p", "f"))
        B = BatchAxes(None)
        points = cloud(15)
        velocity = random(6, 2, 15)
        task = problem.task(
            unknown={
                u: configured(velocity, B, FeatureAxes(shape=(2,)), GeometryAxes(points)),
                p: configured(np.zeros((6, 15)), B, GeometryAxes(points)),
            },
            varying={
                f: configured(
                    random(6, 15, 2), B, GeometryAxes(points), FeatureAxes(shape=(2,))
                )
            },
        )
        assert not errors(task)
        found = layout(task, u)
        assert axis_names(found) == ["p_f"] == axis_names(layout(task, p))
        assert found.components == 2
        assert np.array_equal(found.tensor((4,), NumPyBackend), velocity[4].T)

    def test_a_force_is_no_range(self):
        problem = fixtures.stokes()
        with pytest.raises(TaskError, match="one number per instance"):
            problem.task(
                unknown=[named(problem, "u")], varying={named(problem, "f"): Range(0, 1)}
            )

    @pytest.fixture(name="decoupled")
    def fixture_decoupled(self):
        """u = f and w = g: each unknown depends on one varying function."""
        s = Variable("s", dim=1)
        line = GridGeometry(s, np.linspace(0.0, 1.0, 10)[:, None], name="L")
        u, w, f, g = (FunctionSymbol(Variable(n, dim=1), s) for n in ("u", "w", "f", "g"))
        D = Domain("D", ambient=s)
        problem = Problem((Eq(u, f).on(D), Eq(w, g).on(D)))
        Bf, Bg = BatchAxes(None), BatchAxes(None)

        def build(unknown, g_value=None):
            return problem.task(
                unknown={
                    k: configured(v, *axes, GeometryAxes(line))
                    for k, (v, *axes) in unknown.items()
                },
                varying={
                    f: configured(random(4, 10), Bf, GeometryAxes(line)),
                    g: (
                        g_value
                        if g_value is not None
                        else configured(random(5, 10), Bg, GeometryAxes(line))
                    ),
                },
            )

        return build, (u, w), (Bf, Bg)

    def test_each_unknown_along_the_axis_it_depends_on(self, decoupled):
        build, (u, w), (Bf, Bg) = decoupled
        task = build({u: (np.zeros((4, 10)), Bf), w: (np.zeros((5, 10)), Bg)})
        assert not errors(task)
        assert axis_names(layout(task, u)) == ["p_f"]
        assert axis_names(layout(task, w)) == ["p_g"]

    def test_data_may_vary_along_an_axis_the_unknown_does_not_depend_on(self, decoupled):
        build, (u, _), (Bf, Bg) = decoupled
        task = build({u: (np.zeros((4, 5, 10)), Bf, Bg)})
        assert not errors(task)
        assert axis_names(layout(task, u)) == ["p_f", "p_g"]

    def test_data_along_the_wrong_axis(self, decoupled):
        build, (_, w), (Bf, _) = decoupled
        task = build({w: (np.zeros((4, 10)), Bf)})
        assert any("w depends on g (batch axis p_g)" in m for m in errors(task))

    def test_a_range_the_observed_unknown_does_not_depend_on(self, decoupled):
        build, (u, _), (Bf, _) = decoupled
        task = build({u: (np.zeros((4, 10)), Bf)}, g_value=Range(0.0, 1.0))
        assert not errors(task)

    def test_an_axis_passes_through_a_chain_of_unknowns(self):
        s = Variable("s", dim=1)
        line = GridGeometry(s, np.linspace(0.0, 1.0, 10)[:, None], name="L")
        u, v, f = (FunctionSymbol(Variable(n, dim=1), s) for n in ("u", "v", "f"))
        D = Domain("D", ambient=s)
        problem = Problem((Eq(u, f).on(D), Eq(v, u).on(D)))
        task = problem.task(
            unknown={v: np.zeros((4, 10))},
            varying={f: configured(random(4, 10), BatchAxes(None), GeometryAxes(line))},
        )
        assert not errors(task)
        assert axis_names(layout(task, v)) == ["p_f"]


class TestVaryingSets:
    """One mesh per instance: the axis of a varying set has no data of its own, so
    a BatchAxes no varying function has stands for it."""

    problem = fixtures.poisson()

    def task(self, observations, nu):
        u, f, g, h = (named(self.problem, n) for n in ("u", "f", "g", "h"))
        Omega = next(s for s in self.problem.sets() if str(s) == "Omega")
        return self.problem.task(
            unknown={u: observations},
            varying={Omega: None, **nu},
            fixed={
                f: 1.0,
                g: 0.0,
                h: 0.0,
                **({} if nu else {named(self.problem, "nu"): 1.0}),
            },
        )

    def test_the_mesh_axis_alone(self):
        task = self.task(np.zeros((6, 30)), {})
        assert not errors(task)
        assert axis_names(layout(task, named(self.problem, "u"))) == ["p_Omega"]

    def test_a_fresh_batch_axes_stands_for_the_mesh_axis(self):
        Bnu = BatchAxes(None)
        observations = configured(
            np.zeros((3, 6, 30)), Bnu, BatchAxes(None), GeometryAxes(cloud(30))
        )
        nu = named(self.problem, "nu")
        task = self.task(observations, {nu: configured(np.array([1.0, 2.0, 3.0]), Bnu)})
        assert not errors(task)
        assert axis_names(layout(task, named(self.problem, "u"))) == ["p_nu", "p_Omega"]

    def test_both_axes_without_a_configuration(self):
        nu = named(self.problem, "nu")
        task = self.task(np.zeros((18, 30)), {nu: np.array([1.0, 2.0, 3.0])})
        assert any("depends on 2 batch axes (p_Omega, p_nu)" in m for m in errors(task))


class TestGeometries:
    """The same product of two batch axes on different discretizations."""

    s = Variable("s", dim=1)

    @pytest.mark.parametrize(
        ("geometry", "points", "discretization", "structure"),
        [
            (
                GridGeometry(
                    x,
                    np.stack(
                        np.meshgrid(
                            *[np.linspace(0, 1, n) for n in (4, 5)], indexing="ij"
                        ),
                        -1,
                    ),
                    name="Box",
                ),
                (4, 5),
                Discretization.GRID,
                Structure.GRID,
            ),
            (square_mesh(4), (16,), Discretization.POINTS, Structure.MESH),
            (cloud(12), (12,), Discretization.POINTS, Structure.POINTS),
        ],
        ids=["grid", "mesh", "cloud"],
    )
    def test_a_product_on(self, geometry, points, discretization, structure):
        a, f, u = (FunctionSymbol(Variable(n, dim=1), x) for n in ("a", "f", "u"))
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        where = GeometryAxes(geometry)
        task = learn(
            inputs={
                a: configured(random(3, *points), Ba, where),
                f: configured(random(2, *points), Bf, where),
            },
            outputs={u: configured(np.zeros((2, 3, *points)), Bf, Ba, where)},
        )
        found = layout(task, u)
        assert not errors(task)
        assert axis_names(found) == ["p_f", "p_a"] and found.count == 6
        assert found.discretization is discretization
        assert found.structure is structure and found.sizes == {points}

    def test_a_line(self):
        a, u = (FunctionSymbol(Variable(n, dim=1), self.s) for n in ("a", "u"))
        nu = FunctionSymbol(Variable("nu", dim=1), None)
        line = GeometryAxes(GridGeometry(self.s, np.linspace(0, 1, 8)[:, None], name="L"))
        Ba, Bnu = BatchAxes(None), BatchAxes(None)
        task = learn(
            inputs={
                a: configured(random(3, 8), Ba, line),
                nu: configured(np.ones(4), Bnu),
            },
            outputs={u: configured(np.zeros((3, 4, 8)), Ba, Bnu, line)},
        )
        found = layout(task, u)
        assert not errors(task)
        assert found.where() == "8 grid points of s" and found.count == 12

    def test_points_whose_number_the_configuration_leaves_open(self):
        a, u = (FunctionSymbol(Variable(n, dim=1), x) for n in ("a", "u"))
        nu = FunctionSymbol(Variable("nu", dim=1), None)
        Ba, Bnu = BatchAxes(None), BatchAxes(None)
        anywhere = GeometryAxes(PlaceholderGeometry(x), shape=(None,))
        task = learn(
            inputs={
                a: configured(random(3, 10), Ba, anywhere),
                nu: configured(np.ones(2), Bnu),
            },
            outputs={u: configured(np.zeros((2, 3, 10)), Bnu, Ba, anywhere)},
        )
        found = layout(task, u)
        assert not errors(task)
        assert found.discretization is Discretization.POINTS and not found.placed
        assert axis_names(found) == ["p_nu", "p_a"]


class TestKindsOfData:
    a = FunctionSymbol(Variable("a", dim=1), x)
    f = FunctionSymbol(Variable("f", dim=1), x)
    u = FunctionSymbol(Variable("u", dim=1), x)
    anywhere = GeometryAxes(cloud(14))

    def product(self, a_value, f_value, u_value, stored=("a", "f")):
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        tokens = {"a": Ba, "f": Bf}
        return learn(
            inputs={
                self.a: configured(a_value, Ba, self.anywhere),
                self.f: configured(f_value, Bf, self.anywhere),
            },
            outputs={
                self.u: configured(u_value, *(tokens[n] for n in stored), self.anywhere)
            },
        )

    def test_torch_tensors(self):
        array = np.arange(3 * 2 * 14, dtype=np.float64).reshape(3, 2, 14)
        values = TorchBackend.from_numpy(array, Float64)
        task = self.product(
            TorchBackend.from_numpy(np.zeros((3, 14))),
            TorchBackend.from_numpy(np.zeros((2, 14))),
            values,
        )
        found = layout(task, self.u)
        assert not errors(task) and found.count == 6
        found_values = TorchBackend.to_numpy(found.tensor((2, 1), TorchBackend))
        np.testing.assert_array_equal(found_values, array[2, 1][..., None])

    def test_a_memory_map(self, tmp_path):
        path = tmp_path / "u.npy"
        np.save(path, np.arange(3 * 2 * 14, dtype=float).reshape(3, 2, 14))
        values = np.load(path, mmap_mode="r")
        task = self.product(np.zeros((3, 14)), np.zeros((2, 14)), values)
        found = layout(task, self.u)
        assert found.batch_shape == (3, 2)
        assert np.array_equal(found.tensor((1, 1), NumPyBackend), values[1, 1][..., None])

    def test_single_instances(self):
        task = self.product(np.zeros((1, 14)), np.zeros((1, 14)), np.zeros((1, 1, 14)))
        found = layout(task, self.u)
        assert found.count == 1 and str(found).startswith(
            "u: 1 sample (1 × 1 over p_a, p_f)"
        )

    def test_an_output_without_a_configuration_along_the_one_axis(self):
        task = learn(
            inputs={
                self.a: configured(np.zeros((3, 14)), BatchAxes(None), self.anywhere)
            },
            outputs={self.u: np.zeros((3, 14))},
        )
        assert not errors(task)
        assert axis_names(layout(task, self.u)) == ["sample"]

    def test_a_vector_parameter_per_instance(self):
        b = FunctionSymbol(Variable("b", dim=3), None)
        Bb = BatchAxes(None)
        task = learn(
            inputs={b: configured(random(4, 3), Bb, FeatureAxes(shape=(3,)))},
            outputs={self.u: configured(np.zeros((4, 14)), Bb, self.anywhere)},
        )
        found = layout(task, b)
        assert found.discretization is Discretization.VALUES and found.components == 3

    def test_a_vector_field_with_its_components_after_the_batch_axes(self):
        v = FunctionSymbol(Variable("v", dim=2), x)
        w = FunctionSymbol(Variable("w", dim=2), x)
        Bv, Ba = BatchAxes(None), BatchAxes(None)
        values = random(3, 4, 2, 14)
        task = learn(
            inputs={
                v: configured(
                    random(4, 14, 2), Bv, self.anywhere, FeatureAxes(shape=(2,))
                ),
                self.a: configured(random(3, 14), Ba, self.anywhere),
            },
            outputs={
                w: configured(values, Ba, Bv, FeatureAxes(shape=(2,)), self.anywhere)
            },
        )
        found = layout(task, w)
        assert not errors(task)
        assert axis_names(found) == ["p_a", "p_v"] and found.components == 2
        assert np.array_equal(found.tensor((2, 3), NumPyBackend), values[2, 3].T)

    def test_batch_axes_after_other_axes_are_refused(self):
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        with pytest.raises(TaskError, match="come first"):
            learn(
                inputs={
                    self.a: configured(np.zeros((3, 14)), Ba, self.anywhere),
                    self.f: configured(np.zeros((2, 14)), Bf, self.anywhere),
                },
                outputs={self.u: configured(np.zeros((3, 14, 2)), Ba, self.anywhere, Bf)},
            )

    def test_samples_of_different_sizes(self):
        anywhere = GeometryAxes(PlaceholderGeometry(x), shape=(None,))
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        task = learn(
            inputs={
                self.a: configured([np.zeros(n) for n in (10, 12, 14)], Ba, anywhere),
                self.f: configured(np.zeros((2, 10)), Bf, anywhere),
            },
            outputs={
                self.u: configured(
                    [np.zeros((2, n)) for n in (10, 12, 14)], Ba, Bf, anywhere
                )
            },
        )
        found = layout(task, self.u)
        assert not errors(task)
        assert found.batch_shape == (3, 2) and found.varies
        assert found.where() == "10 to 14 points"

    def test_samples_of_different_sizes_start_with_the_same_batch_lengths(self):
        anywhere = GeometryAxes(PlaceholderGeometry(x), shape=(None,))
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        with pytest.raises(TaskError, match="different batch lengths"):
            learn(
                inputs={
                    self.a: configured([np.zeros(n) for n in (10, 12)], Ba, anywhere),
                    self.f: configured(np.zeros((2, 10)), Bf, anywhere),
                },
                outputs={
                    self.u: configured(
                        [np.zeros((2, 10)), np.zeros((3, 12))], Ba, Bf, anywhere
                    )
                },
            )


class TestLearn:
    a = FunctionSymbol(Variable("a", dim=1), x)
    f = FunctionSymbol(Variable("f", dim=1), x)
    nu = FunctionSymbol(Variable("nu", dim=1), None)
    u = FunctionSymbol(Variable("u", dim=1), x)
    v = FunctionSymbol(Variable("v", dim=1), x)
    points = GeometryAxes(cloud(10))

    def field(self, count, token, seed=0):
        return configured(random(count, 10, seed=seed), token, self.points)

    def test_two_inputs_shared_and_a_third_apart(self):
        B, Bnu = BatchAxes(None), BatchAxes(None)
        task = learn(
            inputs={
                self.a: self.field(3, B),
                self.f: self.field(3, B, seed=1),
                self.nu: configured(np.ones(2), Bnu),
            },
            outputs={self.u: configured(np.zeros((2, 3, 10)), Bnu, B, self.points)},
        )
        assert not errors(task)
        assert axis_names(layout(task, self.u)) == ["p_nu", "p_a_f"]
        assert task.sample_count == 6

    def test_outputs_stored_in_different_orders(self):
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        task = learn(
            inputs={self.a: self.field(3, Ba), self.f: self.field(4, Bf)},
            outputs={
                self.u: configured(np.zeros((3, 4, 10)), Ba, Bf, self.points),
                self.v: configured(np.zeros((4, 3, 10)), Bf, Ba, self.points),
            },
        )
        assert not errors(task)
        assert axis_names(layout(task, self.u)) == ["p_a", "p_f"]
        assert axis_names(layout(task, self.v)) == ["p_f", "p_a"]
        assert task.sample_count == 12

    def test_three_axes(self):
        Ba, Bf, Bnu = BatchAxes(None), BatchAxes(None), BatchAxes(None)
        task = learn(
            inputs={
                self.a: self.field(2, Ba),
                self.f: self.field(3, Bf),
                self.nu: configured(np.ones(4), Bnu),
            },
            outputs={
                self.u: configured(np.zeros((4, 2, 3, 10)), Bnu, Ba, Bf, self.points)
            },
        )
        assert task.sample_count == 24 and layout(task, self.u).count == 24

    def test_known_physics_next_to_products(self):
        Omega = domain(MESH)
        problem = Problem((Eq(-div(self.nu * grad(self.u, x), x), self.f).on(Omega),))
        Bf, Bnu = BatchAxes(None), BatchAxes(None)
        task = learn(
            inputs={
                self.f: configured(random(3, 25), Bf, GeometryAxes(MESH)),
                self.nu: configured(np.array([0.5, 1.0]), Bnu),
            },
            outputs={
                self.u: configured(np.zeros((2, 3, 25)), Bnu, Bf, GeometryAxes(MESH))
            },
            problem=problem,
        )
        assert not errors(task)
        found = layout(task, self.u)
        assert axis_names(found) == ["p_nu", "p_f"] and found.placed

    def test_an_output_without_one_of_the_axes(self):
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        task = learn(
            inputs={self.a: self.field(3, Ba), self.f: self.field(4, Bf)},
            outputs={self.u: configured(np.zeros((4, 10)), Bf, self.points)},
        )
        assert any("depends on a (batch axis p_a)" in m for m in errors(task))

    def test_inputs_along_one_axes_with_different_lengths(self):
        B = BatchAxes(None)
        with pytest.raises(TaskError, match="along sample pair up.*f has 4, others a: 3"):
            learn(
                inputs={self.a: self.field(3, B), self.f: self.field(4, B)},
                outputs=[self.u],
            )

    def test_a_fixed_number_of_instances_in_the_configuration(self):
        with pytest.raises(
            TaskError, match="a has 3 samples, but the BatchAxes .* have 4"
        ):
            learn(
                inputs={self.a: configured(random(3, 10), BatchAxes(4), self.points)},
                outputs=[self.u],
            )


class TestDataGivenLater:
    a = FunctionSymbol(Variable("a", dim=1), x)
    f = FunctionSymbol(Variable("f", dim=1), x)
    u = FunctionSymbol(Variable("u", dim=1), x)
    problem = Problem((), functions=(a, f, u))
    points = GeometryAxes(cloud(10))

    def field(self, count, token):
        return configured(random(count, 10), token, self.points)

    def test_observations_before_the_varying_data(self):
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        task = self.problem.task(
            unknown={self.u: configured(np.zeros((3, 4, 10)), Ba, Bf, self.points)},
            varying=[self.a, self.f],
        )
        task.set_data(self.a, self.field(3, Ba))
        with pytest.raises(TaskError, match="along p_f pair up.*f has 5, others u: 4"):
            task.set_data(self.f, self.field(5, Bf))
        task.set_data(self.f, self.field(4, Bf))
        assert not errors(task)

    def test_a_batch_axes_used_twice_is_found_when_its_owner_comes(self):
        Ba = BatchAxes(None)
        task = self.problem.task(
            unknown={self.u: configured(np.zeros((3, 3, 10)), Ba, Ba, self.points)},
            varying=[self.a],
        )
        with pytest.raises(TaskError, match="Two BatchAxes of the data of u"):
            task.set_data(self.a, self.field(3, Ba))

    def test_new_data_of_a_varying_function(self):
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        task = self.problem.task(
            unknown={self.u: configured(np.zeros((3, 4, 10)), Ba, Bf, self.points)},
            varying={self.a: self.field(3, Ba), self.f: self.field(4, Bf)},
        )
        task.set_data(self.f, self.field(4, BatchAxes(None)))
        assert not errors(task)
        assert axis_names(layout(task, self.u)) == ["p_a", "p_f"]

    def test_an_analysis_keeps_the_data_it_was_made_with(self):
        Ba = BatchAxes(None)
        task = self.problem.task(
            unknown={self.u: configured(np.zeros((3, 10)), Ba, self.points)},
            varying={self.a: self.field(3, Ba), self.f: None},
        )
        ctx = AnalysisContext(task)
        assert ctx.sample_layouts[self.u].count == 3
        Bf = BatchAxes(None)
        task.set_data(self.f, self.field(2, Bf))
        task.set_data(self.u, configured(np.zeros((3, 2, 10)), Ba, Bf, self.points))
        assert ctx.sample_layouts[self.u].count == 3
        assert AnalysisContext(task).sample_layouts[self.u].count == 6


class TestRanges:
    """-div(nu grad u) + mu u = 0, with nu and mu varying."""

    nu = FunctionSymbol(Variable("nu", dim=1), None)
    mu = FunctionSymbol(Variable("mu", dim=1), None)
    u = FunctionSymbol(Variable("u", dim=1), x)
    Omega = Domain("Omega", ambient=x)
    problem = Problem((Eq(-div(nu * grad(u, x), x) + mu * u, 0).on(Omega),))

    def test_a_sweep_over_ranges_without_observations(self):
        task = self.problem.task(
            unknown=[self.u], varying={self.nu: Range(0.1, 1.0), self.mu: Range(1, 10)}
        )
        assert not errors(task) and not AnalysisContext(task).sample_layouts
        assert AnalysisContext(task).inherited_batch_axes[self.u] == (
            task.batch_axes[self.mu],
            task.batch_axes[self.nu],
        )

    def test_observations_along_a_range(self):
        task = self.problem.task(
            unknown={self.u: np.zeros((4, 10))},
            varying={self.nu: Range(0.1, 1.0)},
            fixed={self.mu: 1.0},
        )
        assert any("whose values are not given" in m for m in errors(task))

    def test_one_parameter_with_values_and_one_by_range(self):
        Bnu = BatchAxes(None)
        task = self.problem.task(
            unknown={self.u: configured(np.zeros((4, 10)), Bnu, GeometryAxes(cloud(10)))},
            varying={
                self.nu: configured(np.linspace(0.1, 1.0, 4), Bnu),
                self.mu: Range(1, 10),
            },
        )
        found = errors(task)
        assert any("depend on mu (batch axis p_mu)" in m for m in found)

    def test_a_range_has_no_configuration(self):
        with pytest.raises(TaskError, match="no array"):
            self.problem.task(
                unknown=[self.u],
                varying={
                    self.nu: FunctionData(
                        Range(0, 1), config=DataConfiguration(BatchAxes(None))
                    )
                },
                fixed={self.mu: 1.0},
            )
