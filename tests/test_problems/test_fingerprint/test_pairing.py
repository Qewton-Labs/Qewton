"""How the drawn samples of inputs and outputs pair up when the data varies along
several batch axes, and what the measurement measures on them."""

# pylint: disable=missing-function-docstring,missing-class-docstring
# pylint: disable=invalid-name  # names mirror the notation: Omega, Ba
import numpy as np
import pytest
import torch

from qewton.config.axes import BatchAxes, GeometryAxes
from qewton.config.variables import TimeVariable, Variable
from qewton.geometries import Geometry, GridGeometry, Interval, PointCloud
from qewton.problems.equations import (
    ArrayData,
    Boundary,
    Domain,
    DomainData,
    Eq,
    Part,
    Problem,
    Slice,
    d,
    div,
    grad,
    lap,
)
from qewton.problems.equations.tests.catalog import scalar
from qewton.problems.fingerprint import (
    DataFeature,
    Fingerprint,
    Linearity,
    MappingFeature,
    Measurement,
    MeasurementFeature,
    SampledValues,
)
from qewton.problems.fingerprint.tests.arrays import configured, learned

x, s = Variable("x", dim=2), Variable("s", dim=1)
t = TimeVariable()
GRID = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)
LINE = GridGeometry(s, GRID[:, None], name="L")
CLOUD = PointCloud(x, np.random.default_rng(3).random((16, 2)))
BOTTOM = PointCloud(x, np.c_[np.linspace(0.0, 1.0, 6), np.zeros(6)])
TIMES = GridGeometry(t, np.linspace(0.0, 1.0, 5)[:, None], name="I")


def modes(count, seed, wave=np.sin):
    """`count` smooth periodic samples on the line, of three modes each."""
    weights = np.random.default_rng(seed).normal(size=(count, 3))
    return sum(weights[:, [k]] * wave((k + 1) * GRID) for k in range(3))


def drawn(task, count=10, seed=0):
    return SampledValues.draw(task, count, seed=seed)


def by_name(values):
    return {f.name: f for f in values.functions}


def batch_of(sampled):
    """The batch axes of the data of `sampled`, as the task bound them."""
    axes = sampled.data.layout.configuration.axes
    return tuple(a for a in axes if isinstance(a, BatchAxes))


def column(sampled, row):
    """The drawn sample of `sampled` at `row`, without its component axis."""
    return np.asarray(sampled.tensors[row])[..., 0]


def linearity(task) -> Fingerprint:
    return Fingerprint.of(task, Measurement(measures=[Linearity]))


def poisson_with_boundary_data():
    """-lap u = f on Omega and u = g on its bottom side, with (f, g, u)."""
    source, data, solution = scalar("f", x), scalar("g", x), scalar("u", x)
    Omega = Domain("Omega", ambient=x)
    bottom = Part("bottom", Boundary(Omega))
    problem = Problem(
        [Eq(-lap(solution, x), source, on=Omega), Eq(solution, data, on=bottom)]
    )
    return problem, (source, data, solution)


def heat():
    """∂_t w - lap w = f on Omega × I with a constant source f, and w = w0 at
    t = 0, with (w, w0, f)."""
    w, w0, source = scalar("w", x * t), scalar("w0", x), scalar("f", None)
    Omega, I = Domain("Omega", ambient=x), Domain("I", ambient=t)
    problem = Problem(
        [
            Eq(d(w, t) - lap(w, x), source, on=Omega * I),
            Eq(w, w0, on=Omega * Slice(t, 0.0)),
        ]
    )
    return problem, (w, w0, source)


def cooling(initial, sources):
    """w_ij(t) = w0_i e^(-t) + f_j (1 - e^(-t)) at the times of TIMES, stored
    (initial data, sources, times, points)."""
    decay = np.exp(-np.linspace(0.0, 1.0, 5))[None, None, :, None]
    return initial[:, None, None, :] * decay + sources[None, :, None, None] * (1 - decay)


a, f, u = scalar("a", s), scalar("f", s), scalar("u", s)


@pytest.fixture(name="product", scope="module")
def fixture_product():
    """u_ij = a_i + 2 f_j on a periodic line: inputs along two batch axes, the
    output along both."""
    a_values, f_values = modes(6, 0), modes(5, 1, np.cos)
    values = a_values[:, None, :] + 2 * f_values[None, :, :]
    return a_values, f_values, values


def learned_product(product, stored=("a", "f")):
    a_values, f_values, values = product
    Ba, Bf = BatchAxes(None), BatchAxes(None)
    tokens = {"a": Ba, "f": Bf}
    if stored == ("f", "a"):
        values = values.transpose(1, 0, 2).copy()
    return learned(
        {
            a: configured(a_values, Ba, GeometryAxes(LINE)),
            f: configured(f_values, Bf, GeometryAxes(LINE)),
        },
        {u: configured(values, *(tokens[n] for n in stored), GeometryAxes(LINE))},
    )


class TestDrawing:
    @pytest.mark.parametrize("stored", [("a", "f"), ("f", "a")])
    def test_each_output_sample_meets_the_inputs_of_its_instance(self, product, stored):
        values = drawn(learned_product(product, stored), count=12, seed=1)
        pairing, found = values.pairing, by_name(values)
        inputs = (*batch_of(found["a"]), *batch_of(found["f"]))
        assert set(map(id, pairing.axes)) == set(map(id, inputs))
        for i in range(pairing.count):
            rows = {name: pairing.rows_of(sampled)[i] for name, sampled in found.items()}
            expected = column(found["a"], rows["a"]) + 2 * column(found["f"], rows["f"])
            assert np.allclose(column(found["u"], rows["u"]), expected)

    def test_the_stored_order_draws_the_same_instances(self, product):
        first = drawn(learned_product(product, ("a", "f")), seed=4).pairing.instances
        again = drawn(learned_product(product, ("f", "a")), seed=4).pairing.instances
        assert again == first

    def test_inputs_draw_each_index_once(self, product):
        values = drawn(learned_product(product), count=12, seed=2)
        pairing, found = values.pairing, by_name(values)
        indices_of_a = sorted({index[0] for index in pairing.instances})
        assert found["a"].entries == tuple((i,) for i in indices_of_a)
        assert found["u"].count == pairing.count == 12

    def test_the_same_seed_draws_the_same_instances(self, product):
        task = learned_product(product)
        assert (
            drawn(task, seed=5).pairing.instances == drawn(task, seed=5).pairing.instances
        )
        assert (
            drawn(task, seed=5).pairing.instances != drawn(task, seed=6).pairing.instances
        )

    def test_all_instances_when_there_are_few(self, product):
        values = drawn(learned_product(product), count=100)
        assert values.pairing.count == 30 == values.count


class TestMeasures:
    def test_every_measure_runs_on_a_product(self, product):
        found = Fingerprint.of(learned_product(product), Measurement(samples=20))
        assert "IntrinsicDimension" in found[MeasurementFeature.MEASURES]
        assert found[MeasurementFeature.SKIPPED] == ("IntrinsicDimension",)
        assert found.feature(MeasurementFeature.SKIPPED).why == (
            "IntrinsicDimension: a: needs 10 or more drawn samples (6 drawn); "
            "f: needs 10 or more drawn samples (5 drawn)"
        )
        assert found[DataFeature.SAMPLES] == 30
        assert found[MeasurementFeature.SAMPLES] == 20
        assert found[MappingFeature.LINEAR_SCORE] > 0.99
        assert "20 paired instances" in found.feature(MeasurementFeature.SAMPLES).why

    def test_a_bilinear_product_is_not_linear(self):
        rng = np.random.default_rng(0)
        g, h, w = scalar("g", x), scalar("h", x), scalar("w", x)
        g_values, h_values = rng.normal(size=(12, 16)), rng.normal(size=(10, 16))
        Bg, Bh = BatchAxes(None), BatchAxes(None)
        task = learned(
            {
                g: configured(g_values, Bg, GeometryAxes(CLOUD)),
                h: configured(h_values, Bh, GeometryAxes(CLOUD)),
            },
            {
                w: configured(
                    g_values[:, None] * h_values[None, :], Bg, Bh, GeometryAxes(CLOUD)
                )
            },
        )
        assert linearity(task)[MappingFeature.LINEAR_SCORE] < 0.5

    def test_torch_data(self, product):
        found = linearity(learned_product(tuple(torch.tensor(v) for v in product)))
        assert found[MeasurementFeature.BACKEND] == "TorchBackend"
        assert found[MappingFeature.LINEAR_SCORE] > 0.99

    def test_samples_whose_points_change_are_counted_but_not_regressed(self):
        g, w, nu = scalar("g", x), scalar("w", x), scalar("nu", None)
        rng = np.random.default_rng(1)
        g_values = [rng.random(n) for n in (10, 12, 14, 11)]
        w_values = [
            np.stack([sample * k for k in (1.0, 2.0, 3.0)]) for sample in g_values
        ]
        anywhere = GeometryAxes(Geometry(x), shape=(None,))
        Bg, Bnu = BatchAxes(None), BatchAxes(None)
        task = learned(
            {
                g: configured(g_values, Bg, anywhere),
                nu: configured(np.array([1.0, 2.0, 3.0]), Bnu),
            },
            {w: configured(w_values, Bg, Bnu, anywhere)},
        )
        found = linearity(task)
        assert found[DataFeature.SAMPLES] == 12
        assert found.feature(MeasurementFeature.SKIPPED).why == (
            "Linearity: g, w: needs the same points in every sample"
        )


class TestTasks:
    def test_interior_and_boundary_data_on_a_cloud(self):
        """u = M f + N g: a source at interior points and data on the boundary."""
        problem, (source, data, solution) = poisson_with_boundary_data()
        rng = np.random.default_rng(2)
        f_values, g_values = rng.normal(size=(8, 16)), rng.normal(size=(7, 6))
        interior, boundary = rng.normal(size=(16, 16)), rng.normal(size=(16, 6))
        values = (f_values @ interior.T)[:, None] + (g_values @ boundary.T)[None, :]
        Bf, Bg = BatchAxes(None), BatchAxes(None)
        task = problem.task(
            unknowns=[solution],
            given={
                source: configured(f_values, Bf, GeometryAxes(CLOUD)),
                data: configured(g_values, Bg, GeometryAxes(BOTTOM)),
            },
            observed={solution: configured(values, Bf, Bg, GeometryAxes(CLOUD))},
        )
        found = linearity(task)
        assert found[DataFeature.SAMPLES] == 56
        assert found[MappingFeature.LINEAR_SCORE] > 0.99

    def test_a_sweep_over_three_parameters(self):
        parameters = [scalar(name, None) for name in ("nu", "mu", "kappa")]
        w = scalar("w", x)
        shapes = np.random.default_rng(4).normal(size=(3, 16))
        lengths = (4, 3, 2)
        values = [np.linspace(1.0, 2.0, n) for n in lengths]
        grids = np.meshgrid(*values, indexing="ij")
        observations = sum(g[..., None] * shape for g, shape in zip(grids, shapes))
        tokens = [BatchAxes(None) for _ in lengths]
        task = learned(
            {p: configured(v, token) for p, v, token in zip(parameters, values, tokens)},
            {w: configured(observations, *tokens, GeometryAxes(CLOUD))},
        )
        found = Fingerprint.of(task, Measurement(samples=20, measures=[Linearity]))
        assert found[DataFeature.SAMPLES] == 24
        assert found[MeasurementFeature.SAMPLES] == 20
        assert found[MappingFeature.LINEAR_SCORE] > 0.99

    def test_inputs_that_share_one_batch_axes(self):
        g, h, w = scalar("g", s), scalar("h", s), scalar("w", s)
        B = BatchAxes(None)
        task = learned(
            {
                g: configured(modes(9, 0), B, GeometryAxes(LINE)),
                h: configured(modes(9, 1), B, GeometryAxes(LINE)),
            },
            {w: configured(modes(9, 2), B, GeometryAxes(LINE))},
        )
        found = by_name(drawn(task, count=5))
        assert found["g"].entries == found["h"].entries == found["w"].entries
        assert Fingerprint.of(task)[DataFeature.SAMPLES] == 9

    def test_time_dependent_observations_of_a_product(self):
        problem, (w, w0, source) = heat()
        rng = np.random.default_rng(5)
        w0_values, f_values = rng.normal(size=(6, 16)), np.linspace(0.0, 1.0, 4)
        Bw0, Bf = BatchAxes(None), BatchAxes(None)
        task = problem.task(
            unknowns=[w],
            given={
                w0: configured(w0_values, Bw0, GeometryAxes(CLOUD)),
                source: configured(f_values, Bf),
            },
            observed={
                w: configured(
                    cooling(w0_values, f_values),
                    Bw0,
                    Bf,
                    GeometryAxes(TIMES),
                    GeometryAxes(CLOUD),
                )
            },
        )
        found = linearity(task)
        assert found[DataFeature.SAMPLES] == 24
        assert found[MappingFeature.LINEAR_SCORE] > 0.99


class TestUnpaired:
    @staticmethod
    def copies():
        """v = g and w = h on a line, with (g, h, v, w)."""
        g, h, v, w = (scalar(n, s) for n in ("g", "h", "v", "w"))
        D = Domain("D", ambient=s)
        problem = Problem([Eq(v, g, on=D), Eq(w, h, on=D)])
        return problem, (g, h, v, w)

    def test_outputs_along_different_axes(self):
        problem, (g, h, v, w) = self.copies()
        Bg, Bh = BatchAxes(None), BatchAxes(None)
        task = problem.task(
            unknowns=[v, w],
            given={
                g: configured(modes(6, 0), Bg, GeometryAxes(LINE)),
                h: configured(modes(5, 1), Bh, GeometryAxes(LINE)),
            },
            observed={
                v: configured(modes(6, 0), Bg, GeometryAxes(LINE)),
                w: configured(modes(5, 1), Bh, GeometryAxes(LINE)),
            },
        )
        found = linearity(task)
        assert found.feature(MeasurementFeature.SKIPPED).why == (
            "Linearity: the observations vary along different batch axes"
        )
        assert found[DataFeature.SAMPLES] == 30

    def test_an_input_the_outputs_do_not_vary_with(self):
        problem, (g, h, v, w) = self.copies()
        Bg, Bh = BatchAxes(None), BatchAxes(None)
        task = problem.task(
            unknowns=[v, w],
            given={
                g: configured(modes(6, 0), Bg, GeometryAxes(LINE)),
                h: configured(modes(5, 1), Bh, GeometryAxes(LINE)),
            },
            observed={v: configured(modes(6, 0), Bg, GeometryAxes(LINE))},
        )
        found = linearity(task)
        assert found.feature(MeasurementFeature.SKIPPED).why == (
            "Linearity: the data of h varies along batch axes the observations do not"
        )

    def test_observations_along_a_parameter_drawn_from_a_range(self):
        nu, w = scalar("nu", None), scalar("w", x)
        Omega = Domain("Omega", ambient=x)
        problem = Problem([Eq(-div(nu * grad(w, x), x) + w, 0, on=Omega)])
        B = BatchAxes(None)
        task = problem.task(
            unknowns=[w],
            given={nu: DomainData(Interval(nu.variable, 0.1, 1.0), batch=B)},
            observed={w: ArrayData(np.zeros((4, 16, 1)), batch=B)},
        )
        found = linearity(task)
        assert found.feature(MeasurementFeature.SKIPPED).why == (
            "Linearity: no varying given function has array data"
        )
        assert found[DataFeature.SAMPLES] == 4
