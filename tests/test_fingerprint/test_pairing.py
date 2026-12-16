"""How the drawn samples of inputs and outputs pair up when the data varies along
several batch axes, and what the data analysis measures on them."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, Ba
import numpy as np
import pytest
import torch

import qewton.equations as eq
from qewton.equations import fixtures
from qewton.config import BatchAxes, DataConfiguration, GeometryAxes
from qewton.fingerprint import (
    AnalysisFeature,
    DataAnalysis,
    DataFeature,
    Fingerprint,
    Linearity,
    MappingFeature,
    SampledValues,
)
from qewton.geometries.base import PlaceholderGeometry
from qewton.geometries.discrete.grid_geometry import GridGeometry
from qewton.geometries.discrete.point_cloud import PointCloud

x, s = eq.Variable("x", dim=2), eq.Variable("s", dim=1)
GRID = np.linspace(0.0, 2 * np.pi, 32, endpoint=False)
LINE = GridGeometry(s, GRID[:, None], name="L")
CLOUD = PointCloud(x, np.random.default_rng(3).random((16, 2)))
BOTTOM = PointCloud(x, np.c_[np.linspace(0.0, 1.0, 6), np.zeros(6)])
TIMES = GridGeometry(fixtures.heat().time, np.linspace(0.0, 1.0, 5)[:, None], name="I")


def function(name, *inputs, dim=1):
    return eq.FunctionSymbol(eq.Variable(name, dim=dim), *inputs)


def configured(value, *axes):
    return eq.FunctionData(value, config=DataConfiguration(*axes))


def modes(count, seed, wave=np.sin):
    """`count` smooth periodic samples on the line, of three modes each."""
    weights = np.random.default_rng(seed).normal(size=(count, 3))
    return sum(weights[:, [k]] * wave((k + 1) * GRID) for k in range(3))


def drawn(task, count=10, seed=0):
    return SampledValues.draw(eq.AnalysisContext(task), count, seed=seed)


def by_name(values):
    return {f.name: f for f in values.functions}


def column(sampled, row):
    """The drawn sample of `sampled` at `row`, without its component axis."""
    return np.asarray(sampled.tensors[row])[..., 0]


def named(problem, name):
    return next(f for f in problem.symbols() if f.variable.name == name)


def poisson_with_boundary_data():
    """-lap u = f on Omega and u = g on its bottom side, with (f, g, u)."""
    source, data, solution = function("f", x), function("g", x), function("u", x)
    Omega = eq.Domain("Omega", ambient=x)
    bottom = eq.Part("bottom", eq.Boundary(Omega))
    problem = eq.Problem(
        (
            eq.Eq(-eq.lap(solution, x), source).on(Omega),
            eq.Eq(eq.Restrict(solution, bottom), data).on(bottom),
        )
    )
    return problem, (source, data, solution)


def cooling(initial, sources):
    """w_ij(t) = w0_i e^(-t) + f_j (1 - e^(-t)) at the times of TIMES, stored
    (initial data, sources, times, points)."""
    decay = np.exp(-np.linspace(0.0, 1.0, 5))[None, None, :, None]
    return initial[:, None, None, :] * decay + sources[None, :, None, None] * (1 - decay)


a, f, u = function("a", s), function("f", s), function("u", s)


@pytest.fixture(name="product", scope="module")
def fixture_product():
    """u_ij = a_i + 2 f_j on a periodic line: inputs along two batch axes, the
    output along both."""
    a_values, f_values = modes(6, 0), modes(5, 1, np.cos)
    values = a_values[:, None, :] + 2 * f_values[None, :, :]
    return a_values, f_values, values


def learned(product, stored=("a", "f")):
    a_values, f_values, values = product
    Ba, Bf = BatchAxes(None), BatchAxes(None)
    tokens = {"a": Ba, "f": Bf}
    if stored == ("f", "a"):
        values = values.transpose(1, 0, 2).copy()
    return eq.learn(
        inputs={
            a: configured(a_values, Ba, GeometryAxes(LINE)),
            f: configured(f_values, Bf, GeometryAxes(LINE)),
        },
        outputs={u: configured(values, *(tokens[n] for n in stored), GeometryAxes(LINE))},
    )


class TestDrawing:
    @pytest.mark.parametrize("stored", [("a", "f"), ("f", "a")])
    def test_each_output_sample_meets_the_inputs_of_its_instance(self, product, stored):
        values = drawn(learned(product, stored), count=12, seed=1)
        pairing, found = values.pairing, by_name(values)
        assert [str(axis.name) for axis in pairing.axes] == ["p_a", "p_f"]
        for i in range(pairing.count):
            rows = {name: pairing.rows_of(sampled)[i] for name, sampled in found.items()}
            expected = column(found["a"], rows["a"]) + 2 * column(found["f"], rows["f"])
            assert np.allclose(column(found["u"], rows["u"]), expected)

    def test_the_stored_order_draws_the_same_instances(self, product):
        first = drawn(learned(product, ("a", "f")), seed=4).pairing.instances
        assert drawn(learned(product, ("f", "a")), seed=4).pairing.instances == first

    def test_inputs_draw_each_index_once(self, product):
        values = drawn(learned(product), count=12, seed=2)
        pairing, found = values.pairing, by_name(values)
        indices_of_a = sorted({index[0] for index in pairing.instances})
        assert found["a"].entries == tuple((i,) for i in indices_of_a)
        assert found["u"].count == pairing.count == 12

    def test_the_same_seed_draws_the_same_instances(self, product):
        task = learned(product)
        assert (
            drawn(task, seed=5).pairing.instances == drawn(task, seed=5).pairing.instances
        )
        assert (
            drawn(task, seed=5).pairing.instances != drawn(task, seed=6).pairing.instances
        )

    def test_all_instances_when_there_are_few(self, product):
        values = drawn(learned(product), count=100)
        assert values.pairing.count == 30 == values.count


class TestMeasures:
    def test_every_measure_runs_on_a_product(self, product):
        found = Fingerprint.of(learned(product), analysis=DataAnalysis(samples=20))
        assert "IntrinsicDimension" in found[AnalysisFeature.MEASURES]
        assert found[AnalysisFeature.SKIPPED] == ("IntrinsicDimension",)
        assert found.feature(AnalysisFeature.SKIPPED).why == (
            "IntrinsicDimension: a: needs 10 or more drawn samples (6 drawn); "
            "f: needs 10 or more drawn samples (5 drawn)"
        )
        assert found[DataFeature.SAMPLES] == 30
        assert found[AnalysisFeature.SAMPLES] == 20
        assert found[MappingFeature.LINEAR_SCORE] > 0.99
        assert "20 paired instances" in found.feature(AnalysisFeature.SAMPLES).why

    def test_a_bilinear_product_is_not_linear(self):
        rng = np.random.default_rng(0)
        g, h, w = function("g", x), function("h", x), function("w", x)
        g_values, h_values = rng.normal(size=(12, 16)), rng.normal(size=(10, 16))
        Bg, Bh = BatchAxes(None), BatchAxes(None)
        task = eq.learn(
            inputs={
                g: configured(g_values, Bg, GeometryAxes(CLOUD)),
                h: configured(h_values, Bh, GeometryAxes(CLOUD)),
            },
            outputs={
                w: configured(
                    g_values[:, None] * h_values[None, :], Bg, Bh, GeometryAxes(CLOUD)
                )
            },
        )
        found = Fingerprint.of(task, analysis=DataAnalysis(measures=[Linearity]))
        assert found[MappingFeature.LINEAR_SCORE] < 0.5

    def test_torch_data(self, product):
        a_values, f_values, values = (torch.tensor(v) for v in product)
        found = Fingerprint.of(
            learned((a_values, f_values, values)),
            analysis=DataAnalysis(measures=[Linearity]),
        )
        assert found[AnalysisFeature.BACKEND] == "TorchBackend"
        assert found[MappingFeature.LINEAR_SCORE] > 0.99

    def test_samples_whose_points_change_are_counted_but_not_regressed(self):
        g, w = function("g", x), function("w", x)
        nu = function("nu", None)
        rng = np.random.default_rng(1)
        g_values = [rng.random(n) for n in (10, 12, 14, 11)]
        w_values = [
            np.stack([sample * k for k in (1.0, 2.0, 3.0)]) for sample in g_values
        ]
        anywhere = GeometryAxes(PlaceholderGeometry(x), shape=(None,))
        Bg, Bnu = BatchAxes(None), BatchAxes(None)
        task = eq.learn(
            inputs={
                g: configured(g_values, Bg, anywhere),
                nu: configured(np.array([1.0, 2.0, 3.0]), Bnu),
            },
            outputs={w: configured(w_values, Bg, Bnu, anywhere)},
        )
        found = Fingerprint.of(task, analysis=DataAnalysis(measures=[Linearity]))
        assert found[DataFeature.SAMPLES] == 12
        assert found.feature(AnalysisFeature.SKIPPED).why == (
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
            unknown={solution: configured(values, Bf, Bg, GeometryAxes(CLOUD))},
            varying={
                source: configured(f_values, Bf, GeometryAxes(CLOUD)),
                data: configured(g_values, Bg, GeometryAxes(BOTTOM)),
            },
        )
        found = Fingerprint.of(task, analysis=DataAnalysis(measures=[Linearity]))
        assert found[DataFeature.SAMPLES] == 56
        assert found[MappingFeature.LINEAR_SCORE] > 0.99

    def test_a_sweep_over_three_parameters(self):
        nu, mu, kappa = (function(name, None) for name in ("nu", "mu", "kappa"))
        w = function("w", x)
        problem = eq.Problem((), functions=(nu, mu, kappa, w))
        shapes = np.random.default_rng(4).normal(size=(3, 16))
        lengths = (4, 3, 2)
        values = [np.linspace(1.0, 2.0, n) for n in lengths]
        grids = np.meshgrid(*values, indexing="ij")
        observations = sum(g[..., None] * shape for g, shape in zip(grids, shapes))
        tokens = [BatchAxes(None) for _ in lengths]
        task = problem.task(
            unknown={w: configured(observations, *tokens, GeometryAxes(CLOUD))},
            varying={
                p: configured(v, token)
                for p, v, token in zip((nu, mu, kappa), values, tokens)
            },
        )
        found = Fingerprint.of(
            task, analysis=DataAnalysis(samples=20, measures=[Linearity])
        )
        assert found[DataFeature.SAMPLES] == 24
        assert found[AnalysisFeature.SAMPLES] == 20
        assert found[MappingFeature.LINEAR_SCORE] > 0.99

    def test_inputs_that_share_one_batch_axes(self):
        g, h, w = function("g", s), function("h", s), function("w", s)
        problem = eq.Problem((), functions=(g, h, w))
        B = BatchAxes(None)
        task = problem.task(
            unknown={w: configured(modes(9, 2), B, GeometryAxes(LINE))},
            varying={
                g: configured(modes(9, 0), B, GeometryAxes(LINE)),
                h: configured(modes(9, 1), B, GeometryAxes(LINE)),
            },
        )
        values = drawn(task, count=5)
        found = by_name(values)
        assert found["g"].entries == found["h"].entries == found["w"].entries
        assert Fingerprint.of(task)[DataFeature.SAMPLES] == 9

    def test_time_dependent_observations_of_a_product(self):
        problem = fixtures.heat()
        w, w0, source = (named(problem, n) for n in ("w", "w0", "f"))
        rng = np.random.default_rng(5)
        w0_values, f_values = rng.normal(size=(6, 16)), np.linspace(0.0, 1.0, 4)
        Bw0, Bf = BatchAxes(None), BatchAxes(None)
        task = problem.task(
            unknown={
                w: configured(
                    cooling(w0_values, f_values),
                    Bw0,
                    Bf,
                    GeometryAxes(TIMES),
                    GeometryAxes(CLOUD),
                )
            },
            varying={
                w0: configured(w0_values, Bw0, GeometryAxes(CLOUD)),
                source: configured(f_values, Bf),
            },
        )
        found = Fingerprint.of(task, analysis=DataAnalysis(measures=[Linearity]))
        assert found[DataFeature.SAMPLES] == 24
        assert found[MappingFeature.LINEAR_SCORE] > 0.99


class TestUnpaired:
    def test_outputs_along_different_axes(self):
        g, h, v, w = (function(n, s) for n in ("g", "h", "v", "w"))
        D = eq.Domain("D", ambient=s)
        problem = eq.Problem((eq.Eq(v, g).on(D), eq.Eq(w, h).on(D)))
        Bg, Bh = BatchAxes(None), BatchAxes(None)
        task = problem.task(
            unknown={
                v: configured(modes(6, 0), Bg, GeometryAxes(LINE)),
                w: configured(modes(5, 1), Bh, GeometryAxes(LINE)),
            },
            varying={
                g: configured(modes(6, 0), Bg, GeometryAxes(LINE)),
                h: configured(modes(5, 1), Bh, GeometryAxes(LINE)),
            },
        )
        found = Fingerprint.of(task, analysis=DataAnalysis(measures=[Linearity]))
        why = found.feature(AnalysisFeature.SKIPPED).why
        assert "the outputs vary along different batch axes (v: p_g; w: p_h)" in why
        assert found[DataFeature.SAMPLES] == 5

    def test_an_input_the_outputs_do_not_vary_with(self):
        g, h, v, w = (function(n, s) for n in ("g", "h", "v", "w"))
        D = eq.Domain("D", ambient=s)
        problem = eq.Problem((eq.Eq(v, g).on(D), eq.Eq(w, h).on(D)))
        Bg, Bh = BatchAxes(None), BatchAxes(None)
        task = problem.task(
            unknown={v: configured(modes(6, 0), Bg, GeometryAxes(LINE))},
            varying={
                g: configured(modes(6, 0), Bg, GeometryAxes(LINE)),
                h: configured(modes(5, 1), Bh, GeometryAxes(LINE)),
            },
        )
        found = Fingerprint.of(task, analysis=DataAnalysis(measures=[Linearity]))
        why = found.feature(AnalysisFeature.SKIPPED).why
        assert "some inputs vary along batch axes the outputs do not (h: p_h)" in why

    def test_observations_along_a_parameter_given_by_a_range(self):
        nu, w = function("nu", None), function("w", x)
        Omega = eq.Domain("Omega", ambient=x)
        problem = eq.Problem((eq.Eq(-eq.div(nu * eq.grad(w, x), x) + w, 0).on(Omega),))
        task = problem.task(
            unknown={w: np.zeros((4, 16))}, varying={nu: eq.Range(0.1, 1.0)}
        )
        found = Fingerprint.of(task, analysis=DataAnalysis(measures=[Linearity]))
        assert (
            "the task has no sampled inputs" in found.feature(AnalysisFeature.SKIPPED).why
        )
        assert found[DataFeature.SAMPLES] == 4
