"""Measures of how the sampled fields are made: the spacing of their grids, their
smoothness, their correlation length and the dimension of the set they lie on."""

# pylint: disable=invalid-name  # names mirror the notation: Omega
import numpy as np
import pytest

import qewton.equations as eq
from qewton.config import BatchAxes, DataConfiguration, GeometryAxes
from qewton.fingerprint import (
    AnalysisFeature,
    CorrelationFeature,
    CorrelationLength,
    DataAnalysis,
    DataFeature,
    Fingerprint,
    FourierFeature,
    FourierSpectrum,
    GridSpectra,
    IntrinsicDimension,
    ManifoldFeature,
    PCANetApproach,
    Regularity,
    recommend,
)
from qewton.equations.model import GridSpacing
from qewton.geometries.discrete.grid_geometry import GridGeometry
from qewton.geometries.discrete.mesh import Mesh
from qewton.geometries.discrete.mesh_geometry import MeshGeometry
from qewton.geometries.discrete.point_cloud import PointCloud
from qewton.geometries.discrete.product_mesh_geometry import ProductDiscreteGeometry

s, x = eq.Variable("s", dim=1), eq.Variable("x", dim=2)
N = 128
LINE = np.linspace(0.0, 2 * np.pi, N, endpoint=False)
RNG = np.random.default_rng(0)


def function(name, *inputs):
    return eq.FunctionSymbol(eq.Variable(name, dim=1), *inputs)


f, u = function("f", s), function("u", s)
g, w = function("g", x), function("w", x)


def configured(value, *axes):
    return eq.FunctionData(value, config=DataConfiguration(BatchAxes(None), *axes))


def measured(inputs, outputs, *measures):
    """The fingerprint of learning `outputs` (by default twice the inputs) from
    `inputs`, functions of s unless they are FunctionData of g and w."""
    if isinstance(inputs, eq.FunctionData):
        task = eq.learn(inputs={g: inputs}, outputs={w: outputs})
    else:
        task = eq.learn(
            inputs={f: inputs}, outputs={u: 2 * inputs if outputs is None else outputs}
        )
    return Fingerprint.of(task, analysis=DataAnalysis(measures=list(measures) or None))


def square_mesh(n):
    """The unit square as a mesh of n × n nodes, two triangles per square."""
    ticks = np.linspace(0.0, 1.0, n)
    vertices = [[a, b] for b in ticks for a in ticks]
    cells = []
    for j in range(n - 1):
        for i in range(n - 1):
            corner = j * n + i
            cells.append([corner, corner + 1, corner + n + 1])
            cells.append([corner, corner + n + 1, corner + n])
    return MeshGeometry(x, Mesh(vertices, cells), name="Omega")


def random_field(points, length, count, seed=0):
    """`count` samples of a Gaussian random field at `points` whose correlation
    falls to 1/e at a distance of sqrt(2) `length`."""
    squared = ((points[:, None] - points[None]) ** 2).sum(axis=-1)
    covariance = np.exp(-squared / (2 * length**2)) + 1e-8 * np.eye(len(points))
    factor = np.linalg.cholesky(covariance)
    return (factor @ np.random.default_rng(seed).normal(size=(len(points), count))).T


SHIFTS = RNG.uniform(0.0, 2 * np.pi, 60)
AMPLITUDES = RNG.normal(size=(60, 3))
FAMILIES = {
    "sines": sum(AMPLITUDES[:, [k]] * np.sin((k + 1) * LINE) for k in range(3)),
    "jumps": np.sign(np.sin(LINE - SHIFTS[:, None])) * AMPLITUDES[:, [0]],
    "kinks": np.abs(np.sin(LINE - SHIFTS[:, None])) * AMPLITUDES[:, [0]],
    "noise": RNG.normal(size=(60, N)),
    "polynomials": AMPLITUDES[:, [0]] * (LINE / 7) ** 2 + AMPLITUDES[:, [1]] * LINE,
    "bumps": np.exp(-((LINE - SHIFTS[:, None]) ** 2) / 0.1),
}


class TestGridSpacing:
    def grid(self, ticks):
        axes = np.meshgrid(ticks, np.linspace(0.0, 1.0, 5), indexing="ij")
        return GridGeometry(x, np.stack(axes, -1), name="Box")

    @pytest.mark.parametrize(
        ("ticks", "spacing"),
        [
            (np.linspace(0.0, 1.0, 4), GridSpacing.EVEN),
            (np.linspace(0.0, 1.0, 4) ** 2, GridSpacing.UNEVEN),
        ],
    )
    def test_from_the_geometry_of_the_configuration(self, ticks, spacing):
        data = configured(RNG.random((5, 4, 5)), GeometryAxes(self.grid(ticks)))
        found = measured(data, np.zeros((5, 3)))
        assert found[DataFeature.GRIDS_SPACING] == spacing.value

    def test_from_the_set_the_samples_lie_on(self):
        Box = eq.domain(self.grid(np.linspace(0.0, 1.0, 4)))
        task = eq.learn(
            inputs={g: RNG.random((5, 4, 5))}, outputs={w: np.zeros((5, 3))}, on={g: Box}
        )
        assert Fingerprint.of(task)[DataFeature.GRIDS_SPACING] == "even"

    def test_a_grid_without_a_geometry_is_not_known(self):
        found = measured(eq.FunctionData(RNG.random((5, 4, 5))), np.zeros((5, 3)))
        assert found[DataFeature.GRIDS_SPACING] == "unknown"

    def test_a_time_grid_next_to_points(self):
        t = eq.TimeVariable()
        heat = eq.FunctionSymbol(eq.Variable("T", dim=1), x * t)
        times = GridGeometry(t, (np.linspace(0.0, 1.0, 6) ** 3)[:, None], name="I")
        cloud = PointCloud(x, RNG.random((7, 2)))
        data = configured(RNG.random((3, 6, 7)), GeometryAxes(times), GeometryAxes(cloud))
        task = eq.learn(inputs={f: RNG.random((3, 8))}, outputs={heat: data})
        assert Fingerprint.of(task)[DataFeature.GRIDS_SPACING] == "uneven"

    def test_no_grids_no_spacing(self):
        cloud = PointCloud(x, RNG.random((12, 2)))
        found = measured(
            configured(RNG.random((5, 12)), GeometryAxes(cloud)), np.zeros((5, 3))
        )
        assert DataFeature.GRIDS_SPACING.value not in found.names


class TestRegularity:
    @pytest.mark.parametrize(
        ("family", "regularity"),
        [
            ("sines", Regularity.SMOOTH),
            ("polynomials", Regularity.SMOOTH),
            ("bumps", Regularity.SMOOTH),
            ("kinks", Regularity.KINKS),
            ("jumps", Regularity.JUMPS),
            ("noise", Regularity.ROUGH),
        ],
    )
    def test_of_a_family(self, family, regularity):
        found = measured(FAMILIES[family], None, FourierSpectrum)
        assert found[FourierFeature.INPUTS_REGULARITY] == regularity.value

    @pytest.mark.parametrize(
        ("family", "low", "high"), [("jumps", 1.5, 2.5), ("kinks", 3.5, 4.5)]
    )
    def test_the_decay_exponent(self, family, low, high):
        found = measured(FAMILIES[family], None, FourierSpectrum)
        assert low < found[FourierFeature.INPUTS_DECAY] < high

    def test_a_resolved_smooth_field_has_no_decay_to_fit(self):
        found = measured(FAMILIES["sines"], None, FourierSpectrum)
        assert FourierFeature.INPUTS_DECAY.value not in found.names

    def test_the_roughest_side_counts(self):
        found = measured(FAMILIES["sines"], FAMILIES["jumps"], FourierSpectrum)
        assert found[FourierFeature.INPUTS_REGULARITY] == "smooth"
        assert found[FourierFeature.OUTPUTS_REGULARITY] == "jumps"

    @pytest.mark.parametrize(
        ("decay", "regularity"),
        [
            (None, "smooth"),
            (6.0, "smooth"),
            (4.0, "kinks"),
            (2.0, "jumps"),
            (0.5, "rough"),
        ],
    )
    def test_the_classes(self, decay, regularity):
        assert Regularity.of(decay).value == regularity

    def test_the_window_vanishes_smoothly_at_the_ends(self):
        window = GridSpectra.window((3, 16, 1), (1,))[0, :, 0]
        assert window[0] == 0.0 and window[-1] < 1e-12 and window.max() <= 1.0


class TestCorrelationLength:
    @pytest.mark.parametrize("length", [0.05, 0.15])
    def test_a_random_field_on_a_cloud(self, length):
        points = np.random.default_rng(1).random((300, 2))
        cloud = PointCloud(x, points)
        samples = random_field(points, length, 50)
        found = measured(
            configured(samples, GeometryAxes(cloud)), np.zeros((50, 3)), CorrelationLength
        )
        expected = np.sqrt(2) * length / np.ptp(points, axis=0).max()
        assert found[CorrelationFeature.INPUTS_LENGTH] == pytest.approx(expected, rel=0.2)

    def test_a_constant_field_is_listed_as_skipped(self):
        found = measured(RNG.normal(size=(20, 32)), np.zeros((20, 32)), CorrelationLength)
        assert CorrelationFeature.INPUTS_LENGTH in found
        assert CorrelationFeature.OUTPUTS_LENGTH not in found
        assert found[AnalysisFeature.MEASURES] == ("CorrelationLength",)
        assert found.feature(AnalysisFeature.SKIPPED).why == (
            f"CorrelationLength: u: {CorrelationLength.CONSTANT}"
        )

    def test_on_the_nodes_of_a_mesh_placed_by_its_set(self):
        mesh = square_mesh(15)
        Omega = eq.domain(mesh)
        samples = random_field(mesh.coordinates(), 0.1, 40)
        found = measured(
            eq.FunctionData(samples, on=Omega), np.zeros((40, 3)), CorrelationLength
        )
        assert found[CorrelationFeature.INPUTS_LENGTH] == pytest.approx(0.141, rel=0.25)

    def test_shorter_on_a_grid_for_finer_structure(self):
        coarse, fine = (
            measured(FAMILIES[name], None, CorrelationLength)
            for name in ("sines", "noise")
        )
        assert (
            fine[CorrelationFeature.INPUTS_LENGTH]
            < 0.05
            < coarse[CorrelationFeature.INPUTS_LENGTH]
        )
        assert fine[CorrelationFeature.INPUTS_RESOLUTION] < 4

    def test_a_field_that_stays_correlated(self):
        found = measured(FAMILIES["polynomials"], None, CorrelationLength)
        assert found[CorrelationFeature.INPUTS_LENGTH] == 1.0

    def test_points_in_space_and_time(self):
        t = eq.TimeVariable()
        heat = eq.FunctionSymbol(eq.Variable("T", dim=1), x * t)
        cloud = PointCloud(x, RNG.random((30, 2)))
        times = GridGeometry(t, np.linspace(0.0, 1.0, 8)[:, None], name="I")
        product = ProductDiscreteGeometry([times, cloud])
        data = configured(RNG.normal(size=(20, 8, 30)), GeometryAxes(product))
        task = eq.learn(inputs={f: RNG.random((20, 8))}, outputs={heat: data})
        found = Fingerprint.of(task, analysis=DataAnalysis(measures=[CorrelationLength]))
        assert found[CorrelationFeature.OUTPUTS_LENGTH] < 0.2

    def test_points_whose_positions_are_not_known(self):
        found = measured(RNG.normal(size=(20, 30, 2)).sum(-1), None, CorrelationLength)
        assert found[CorrelationFeature.INPUTS_LENGTH] > 0
        task = eq.learn(
            inputs={g: RNG.normal(size=(20, 30))}, outputs={w: np.zeros((20, 3))}
        )
        skipped = Fingerprint.of(
            task, analysis=DataAnalysis(measures=[CorrelationLength])
        )
        assert skipped.feature(AnalysisFeature.SKIPPED).why == (
            "CorrelationLength: g, w: needs points at known positions (a grid or a "
            "geometry)"
        )


class TestIntrinsicDimension:
    def test_a_linear_family_is_flat(self):
        found = measured(FAMILIES["sines"], None, IntrinsicDimension)
        assert 2.3 < found[ManifoldFeature.INPUTS_DIMENSION] < 4.0
        assert found[ManifoldFeature.INPUTS_CURVED] is False

    def test_a_moving_bump_is_curved(self):
        found = measured(FAMILIES["bumps"], None, IntrinsicDimension)
        assert 0.7 < found[ManifoldFeature.INPUTS_DIMENSION] < 1.4
        assert found[ManifoldFeature.INPUTS_CURVED] is True

    def test_a_parameter(self):
        nu = function("nu", None)
        task = eq.learn(
            inputs={nu: RNG.random(40)}, outputs={u: RNG.random(40)[:, None] * LINE}
        )
        found = Fingerprint.of(task, analysis=DataAnalysis(measures=[IntrinsicDimension]))
        assert 0.7 < found[ManifoldFeature.INPUTS_DIMENSION] < 1.4

    def test_too_few_samples(self):
        found = measured(FAMILIES["sines"][:6], None, IntrinsicDimension)
        assert "10 or more drawn samples" in found.feature(AnalysisFeature.SKIPPED).why

    def test_curved_outputs_count_against_pca_net(self):
        task = eq.learn(inputs={f: FAMILIES["sines"]}, outputs={u: FAMILIES["bumps"]})
        assessment = recommend(task, analysis=DataAnalysis()).of(PCANetApproach)
        (curved,) = (
            c
            for c in assessment.preferences
            if "manifold.outputs.curved" in c.check.reason
        )
        assert curved.points < 0
