"""The data analysis: measures on the values of drawn samples."""

# pylint: disable=invalid-name  # names mirror the notation: Omega
import numpy as np
import pytest
import torch

import qewton.equations as eq
from qewton.backends import NumPyBackend
from qewton.fingerprint import (
    AnalysisFeature,
    DataAnalysis,
    DataFeature,
    FeatureError,
    FeatureKind,
    FeatureName,
    Fingerprint,
    FourierFeature,
    FourierSpectrum,
    Linearity,
    MappingFeature,
    Measure,
    NoiseFeature,
    PodFeature,
    PodSpectrum,
    SampledValues,
    ValueFeature,
    recommend,
)
from qewton.config import BatchAxes, DataConfiguration, FeatureAxes, GeometryAxes
from qewton.geometries.discrete.grid_geometry import GridGeometry
from qewton.geometries.discrete.point_cloud import PointCloud

x = eq.Variable("x", dim=2)
s = eq.Variable("s", dim=1)
f = eq.FunctionSymbol(eq.Variable("f", dim=1), s)
u = eq.FunctionSymbol(eq.Variable("u", dim=1), s)
g = eq.FunctionSymbol(eq.Variable("g", dim=1), x)
w = eq.FunctionSymbol(eq.Variable("w", dim=1), x)
nu = eq.FunctionSymbol(eq.Variable("nu", dim=1), None)

GRID = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)


def sine_samples(count, seed=0):
    """Inputs of three sine modes, and outputs a linear map of them: few POD
    modes, four Fourier modes per axis, periodic, smooth."""
    coefficients = np.random.default_rng(seed).normal(size=(count, 3))
    inputs = sum(coefficients[:, [k]] * np.sin((k + 1) * GRID) for k in range(3))
    outputs = sum(
        coefficients[:, [k]] / (k + 1) * np.cos((k + 1) * GRID) for k in range(3)
    )
    return inputs, outputs


def measured(inputs, outputs, **options):
    task = eq.learn(inputs={f: inputs}, outputs={u: outputs})
    return Fingerprint.of(task, analysis=DataAnalysis(**options))


@pytest.fixture(name="linear", scope="module")
def fixture_linear():
    return measured(*sine_samples(400))


class TestOption:
    def test_without_an_analysis_no_values_are_read(self):
        inputs, outputs = sine_samples(20)
        fingerprint = Fingerprint.of(eq.learn(inputs={f: inputs}, outputs={u: outputs}))
        assert DataFeature.SAMPLES in fingerprint
        assert not fingerprint.group("analysis") and not fingerprint.group("pod")

    def test_the_samples_used_are_reported_last(self, linear):
        assert linear.names[-4:] == tuple(name.value for name in AnalysisFeature)
        assert linear[AnalysisFeature.SAMPLES] == 100
        assert "100 of 400 samples" in linear.feature(AnalysisFeature.SAMPLES).why

    def test_fewer_samples_than_asked_for(self):
        found = measured(*sine_samples(30), samples=500)
        assert found[AnalysisFeature.SAMPLES] == 30
        assert "fewer than the 500" in found.feature(AnalysisFeature.SAMPLES).why

    def test_every_measure_runs_by_default(self, linear):
        assert linear[AnalysisFeature.MEASURES] == tuple(sorted(Measure.registry))
        assert linear[AnalysisFeature.SKIPPED] == ()

    def test_the_user_chooses_the_measures(self):
        found = measured(*sine_samples(50), measures=[PodSpectrum])
        assert found[AnalysisFeature.MEASURES] == ("PodSpectrum",)
        assert PodFeature.OUTPUTS_MODES in found
        assert not found.group("fourier") and not found.group("mapping")

    @pytest.mark.parametrize(
        ("options", "error"),
        [
            ({"samples": 0}, ValueError),
            ({"samples": True}, ValueError),
            ({"measures": [Fingerprint]}, TypeError),
            ({"measures": ["PodSpectrum"]}, TypeError),
            ({"seed": -1}, ValueError),
            ({"seed": 0.5}, ValueError),
            ({"backend": "numpy"}, TypeError),
            ({"backend": Fingerprint}, TypeError),
        ],
    )
    def test_invalid_options_are_refused(self, options, error):
        with pytest.raises(error):
            DataAnalysis(**options)

    def test_a_task_without_samples(self):
        task = eq.learn(inputs=[f], outputs=[u])
        found = Fingerprint.of(task, analysis=DataAnalysis())
        assert found[AnalysisFeature.SAMPLES] == 0
        assert found[AnalysisFeature.SKIPPED] == tuple(sorted(Measure.registry))

    def test_the_same_seed_draws_the_same_samples(self):
        inputs, outputs = sine_samples(300)
        task = eq.learn(inputs={f: inputs}, outputs={u: outputs})
        first = Fingerprint.of(task, analysis=DataAnalysis(seed=3))
        assert first == Fingerprint.of(task, analysis=DataAnalysis(seed=3))

    def test_inputs_and_outputs_draw_the_same_samples(self):
        inputs, outputs = sine_samples(300)
        task = eq.learn(inputs={f: inputs}, outputs={u: outputs})
        values = SampledValues.draw(eq.AnalysisContext(task), 20, seed=5)
        assert values.unpaired is None
        assert len({function.entries for function in values.functions}) == 1

    def test_recommend_reports_the_analysis_at_the_end(self):
        inputs, outputs = sine_samples(50)
        task = eq.learn(inputs={f: inputs}, outputs={u: outputs})
        text = str(recommend(task, analysis=DataAnalysis(samples=20)))
        assert text.splitlines()[-4].startswith("  analysis.samples = 20")
        with pytest.raises(ValueError, match="measured already"):
            recommend(Fingerprint.of(task), analysis=DataAnalysis())


class TestMeasures:
    def test_a_linear_map_of_few_modes(self, linear):
        assert linear[PodFeature.INPUTS_MODES] == 3
        assert linear[PodFeature.OUTPUTS_MODES] == 3
        assert linear[PodFeature.OUTPUTS_RESOLVED] is True
        assert linear[MappingFeature.LINEAR_SCORE] > 0.999
        assert linear[MappingFeature.GAIN] < 0.01

    def test_the_rank_share_compares_with_the_possible_rank(self, linear):
        assert linear[PodFeature.OUTPUTS_RANK_SHARE] == pytest.approx(3 / 64, abs=1e-4)
        why = linear.feature(PodFeature.OUTPUTS_RANK_SHARE).why
        assert why == "u: 3 of 64 modes"
        few = measured(*sine_samples(400), samples=20, measures=[PodSpectrum])
        assert few[PodFeature.OUTPUTS_RANK_SHARE] == pytest.approx(3 / 19, abs=1e-4)

    def test_the_rank_share_reads_the_same_on_a_finer_grid(self):
        coefficients = np.random.default_rng(0).normal(size=(200, 3))
        fine = np.linspace(0.0, 2 * np.pi, 512, endpoint=False)
        inputs = sum(coefficients[:, [k]] * np.sin((k + 1) * fine) for k in range(3))
        found = measured(inputs, inputs**2, measures=[PodSpectrum, FourierSpectrum])
        assert found[PodFeature.INPUTS_RANK_SHARE] == pytest.approx(3 / 99, abs=1e-4)
        assert found[FourierFeature.INPUTS_MODE_SHARE] == pytest.approx(4 / 257, abs=1e-4)

    def test_smooth_periodic_grid_data(self, linear):
        assert linear[FourierFeature.INPUTS_MODES] == 4
        assert linear[FourierFeature.INPUTS_MODE_SHARE] == pytest.approx(4 / 33, abs=1e-4)
        assert linear[FourierFeature.OUTPUTS_TAIL] < 1e-3
        assert linear[FourierFeature.OUTPUTS_PERIODIC] is True
        assert linear[NoiseFeature.OUTPUTS_LEVEL] < 0.01

    def test_values(self, linear):
        assert linear[ValueFeature.FINITE] is True
        assert linear[ValueFeature.CONSTANT] == 0
        assert linear[ValueFeature.SCALE_RATIO] == pytest.approx(1.4, abs=0.1)

    def test_a_nonlinear_noisy_map(self):
        inputs, _ = sine_samples(300)
        rng = np.random.default_rng(1)
        outputs = np.sin(2 * inputs) + 0.3 * rng.normal(size=inputs.shape)
        found = measured(inputs, outputs, samples=200)
        assert found[MappingFeature.LINEAR_SCORE] < 0.5
        assert found[MappingFeature.KERNEL_SCORE] > found[MappingFeature.LINEAR_SCORE]
        assert found[NoiseFeature.OUTPUTS_LEVEL] > 0.2
        assert found[PodFeature.OUTPUTS_MODES] > 10

    def test_data_that_does_not_continue_periodically(self):
        ramp = np.linspace(0.0, 1.0, 32) * np.arange(1.0, 11.0)[:, None]
        found = measured(ramp, ramp**2, measures=[FourierSpectrum])
        assert found[FourierFeature.INPUTS_PERIODIC] is False

    def test_too_few_samples_to_resolve_the_modes(self):
        rng = np.random.default_rng(0)
        found = measured(rng.normal(size=(6, 32)), rng.normal(size=(6, 32)))
        assert found[PodFeature.OUTPUTS_RESOLVED] is False
        assert found[AnalysisFeature.SKIPPED] == (
            "IntrinsicDimension",
            "LearningCurve",
            "Linearity",
        )
        assert "needs 10 or more" in found.feature(AnalysisFeature.SKIPPED).why

    def test_values_that_are_not_finite(self):
        inputs, outputs = sine_samples(20)
        inputs[0, 0] = np.nan
        found = measured(inputs, outputs)
        assert found[ValueFeature.FINITE] is False
        assert PodFeature.INPUTS_MODES not in found and PodFeature.OUTPUTS_MODES in found
        assert "PodSpectrum: f: needs finite values" in (
            found.feature(AnalysisFeature.SKIPPED).why
        )

    def test_a_constant_input(self):
        _, outputs = sine_samples(20)
        found = measured(np.ones((20, 64)), outputs, measures=[])
        assert found[AnalysisFeature.MEASURES] == ()
        found = measured(np.ones((20, 64)), outputs)
        assert found[ValueFeature.CONSTANT] == 1


class TestLayouts:
    def test_fixed_points_of_a_cloud_have_pod_modes_but_no_spectrum(self):
        Omega = eq.domain(PointCloud(x, np.random.default_rng(0).random((40, 2))))
        rng = np.random.default_rng(1)
        task = eq.learn(
            inputs={g: rng.normal(size=(30, 40))},
            outputs={w: rng.normal(size=(30, 40))},
            on={g: Omega, w: Omega},
        )
        found = Fingerprint.of(task, analysis=DataAnalysis())
        assert PodFeature.OUTPUTS_MODES in found
        assert "FourierSpectrum" in found[AnalysisFeature.SKIPPED]
        assert "meshes and point clouds" in found.feature(AnalysisFeature.SKIPPED).why

    def test_points_that_change_between_samples(self):
        clouds = [np.zeros(n) + n for n in [30, 40] * 10]
        task = eq.learn(inputs={g: clouds}, outputs={w: clouds})
        found = Fingerprint.of(task, analysis=DataAnalysis())
        assert found[AnalysisFeature.MEASURES] == ("ValueRanges",)
        assert (
            "Linearity: g, w: needs the same points in every sample"
            in found.feature(AnalysisFeature.SKIPPED).why
        )

    def test_a_vector_field_has_its_components_last(self):
        v = eq.FunctionSymbol(eq.Variable("v", dim=2), s)
        task = eq.learn(inputs={f: np.zeros((4, 16))}, outputs={v: np.zeros((4, 16, 2))})
        values = SampledValues.draw(eq.AnalysisContext(task), 10)
        assert [tuple(fn.stacked.shape) for fn in values.functions] == [
            (4, 16, 1),
            (4, 16, 2),
        ]

    def test_axes_of_a_configuration_are_drawn_in_the_order_of_the_inputs(self):
        t = eq.TimeVariable()
        v = eq.FunctionSymbol(eq.Variable("v", dim=2), s * t)
        stored = np.random.default_rng(2).normal(size=(6, 2, 5, 16))  # (B, c, t, s)
        times = GridGeometry(t, np.linspace(0.0, 1.0, 5)[:, None])
        config = DataConfiguration(
            BatchAxes(None),
            FeatureAxes(shape=(2,)),
            GeometryAxes(times),
            GeometryAxes(GridGeometry(s, GRID[:16, None])),
        )
        task = eq.learn(
            inputs={f: np.zeros((6, 16))},
            outputs={v: eq.FunctionData(stored, config=config)},
        )
        values = SampledValues.draw(eq.AnalysisContext(task), 6)
        (drawn,) = values.side(values.functions[-1].side)
        assert drawn.grid and tuple(drawn.stacked.shape) == (6, 16, 5, 2)
        assert np.allclose(
            drawn.stacked, stored.transpose(0, 3, 2, 1)[[i for (i,) in drawn.entries]]
        )


class TestTasksBeyondLearning:
    def test_a_sweep_with_a_parameter_array(self):
        problem = eq.Problem((), functions=(nu, g))
        task = problem.task(unknown=[g], varying={nu: np.linspace(1.0, 2.0, 30)})
        found = Fingerprint.of(task, analysis=DataAnalysis())
        assert found[DataFeature.SAMPLES] == 30
        assert found[DataFeature.INPUTS_DISCRETIZATIONS] == ("one value per sample",)
        assert "no sampled outputs" in found.feature(AnalysisFeature.SKIPPED).why

    def test_a_sweep_with_observations_pairs_them_with_the_parameter(self):
        problem = eq.Problem((), functions=(nu, g))
        values = np.linspace(1.0, 2.0, 30)
        observations = values[:, None] * np.linspace(0.0, 1.0, 12)
        task = problem.task(unknown={g: observations}, varying={nu: values})
        found = Fingerprint.of(task, analysis=DataAnalysis())
        assert found[MappingFeature.LINEAR_SCORE] > 0.999

    def test_observations_along_an_axis_that_cannot_be_told_do_not_pair_up(self):
        mu = eq.FunctionSymbol(eq.Variable("mu", dim=1), None)
        problem = eq.Problem((), functions=(nu, mu, g))
        task = problem.task(
            unknown={g: np.zeros((20, 12))},
            varying={nu: np.ones(4), mu: np.ones(5)},
        )
        found = Fingerprint.of(task, analysis=DataAnalysis(measures=[Linearity]))
        why = found.feature(AnalysisFeature.SKIPPED).why
        assert "the batch axes of g are not known" in why

    def test_observations_of_every_combination_pair_with_both_parameters(self):
        mu = eq.FunctionSymbol(eq.Variable("mu", dim=1), None)
        problem = eq.Problem((), functions=(nu, mu, g))
        cloud = PointCloud(x, np.random.default_rng(1).random((12, 2)))
        nu_values, mu_values = np.linspace(1.0, 2.0, 4), np.linspace(-1.0, 1.0, 3)
        shapes = np.random.default_rng(2).normal(size=(2, 12))
        observations = (
            nu_values[:, None, None] * shapes[0]
            + 2 * mu_values[None, :, None] * shapes[1]
        )
        Bnu, Bmu = BatchAxes(None), BatchAxes(None)
        task = problem.task(
            unknown={
                g: eq.FunctionData(
                    observations, config=DataConfiguration(Bnu, Bmu, GeometryAxes(cloud))
                )
            },
            varying={
                nu: eq.FunctionData(nu_values, config=DataConfiguration(Bnu)),
                mu: eq.FunctionData(mu_values, config=DataConfiguration(Bmu)),
            },
        )
        drawn = SampledValues.draw(eq.AnalysisContext(task), 6, seed=0)
        assert drawn.pairing is not None and drawn.pairing.count == 6
        assert {f.name: f.count for f in drawn.functions}["g"] == 6
        found = Fingerprint.of(task, analysis=DataAnalysis(measures=[Linearity]))
        assert found[AnalysisFeature.SAMPLES] == 12
        assert found[MappingFeature.LINEAR_SCORE] > 0.99

    def test_an_inverse_problem_measures_its_observations(self):
        problem = eq.Problem((), functions=(g,))
        task = problem.task(unknown={g: np.sin(np.linspace(0.0, 3.0, 50))})
        found = Fingerprint.of(task, analysis=DataAnalysis())
        assert found[AnalysisFeature.SAMPLES] == 1
        assert found[ValueFeature.FINITE] is True
        assert "no sampled inputs" in found.feature(AnalysisFeature.SKIPPED).why


class TestBackends:
    def test_torch_data_is_measured_by_torch(self):
        inputs, outputs = sine_samples(200)
        numpy = measured(inputs, outputs)
        torched = measured(torch.tensor(inputs), torch.tensor(outputs))
        assert torched[AnalysisFeature.BACKEND] == "TorchBackend"
        for feature in numpy:
            if feature.group in ("values", "pod", "fourier", "noise", "mapping"):
                assert torched[feature.name] == pytest.approx(feature.value, abs=1e-3)

    def test_the_backend_can_be_chosen(self):
        inputs, outputs = sine_samples(50)
        found = measured(torch.tensor(inputs), outputs, backend=NumPyBackend)
        assert found[AnalysisFeature.BACKEND] == "NumPyBackend"

    def test_mixed_backends_are_measured_by_numpy(self, caplog):
        inputs, outputs = sine_samples(50)
        found = measured(torch.tensor(inputs), outputs, measures=[PodSpectrum])
        assert found[AnalysisFeature.BACKEND] == "NumPyBackend"
        assert "several backends (NumPyBackend, TorchBackend)" in caplog.text


class TestNewMeasures:
    def test_a_measure_cannot_take_the_name_of_an_extractor(self):
        with pytest.raises(FeatureError, match="already taken"):

            class Samples(Measure):  # pylint: disable=unused-variable,abstract-method
                produces = (DataFeature.SAMPLES,)

    def test_a_measure_of_its_own(self):
        class LargestFeature(FeatureName):
            VALUE = "largest.value", FeatureKind.FLOAT, "The largest drawn value."

        class Largest(Measure, register=False):
            produces = tuple(LargestFeature)

            def measure(self, values):
                calc = values.calc
                largest = max(
                    calc.number(calc.math.amax(fn.flat)) for fn in values.select()
                )
                yield self.feature(LargestFeature.VALUE, largest)

        inputs, outputs = sine_samples(20)
        found = measured(inputs, 2 * outputs + 5, measures=[Largest])
        assert found[LargestFeature.VALUE] == pytest.approx(np.max(2 * outputs + 5))
        assert found[AnalysisFeature.MEASURES] == ("Largest",)
