"""The measurement: measures on the values of drawn samples."""

# pylint: disable=missing-function-docstring,missing-class-docstring
# pylint: disable=invalid-name  # names mirror the notation: Omega
import numpy as np
import pytest
import torch

from qewton.backends import NumPyBackend
from qewton.config.axes import BatchAxes, FeatureAxes, GeometryAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.variables import TimeVariable, Variable
from qewton.geometries import GridGeometry, PointCloud
from qewton.problems.equations import ArrayData, FunctionSymbol, Problem, domain
from qewton.problems.equations.tests.catalog import scalar
from qewton.problems.fingerprint import (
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
    Measurement,
    MeasurementFeature,
    NoiseFeature,
    PodFeature,
    PodSpectrum,
    SampledValues,
    ValueFeature,
)
from qewton.problems.fingerprint.tests.arrays import configured, learned, paired, stored

x, s = Variable("x", dim=2), Variable("s", dim=1)
f, u = scalar("f", s), scalar("u", s)
g, w = scalar("g", x), scalar("w", x)
nu = scalar("nu", None)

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


def task_of(inputs, outputs):
    """The task of learning u from f, from pairs of samples."""
    return paired({f: inputs}, {u: outputs})


def measured(inputs, outputs, **options):
    return Fingerprint.of(task_of(inputs, outputs), Measurement(**options))


@pytest.fixture(name="linear", scope="module")
def fixture_linear():
    return measured(*sine_samples(400))


@pytest.fixture(name="registry")
def fixture_registry():
    """The measures registered in a test are removed after it."""
    kept = dict(Measure.registry)
    yield Measure.registry
    Measure.registry.clear()
    Measure.registry.update(kept)


class TestOption:
    def test_without_a_measurement_no_values_are_read(self):
        fingerprint = Fingerprint.of(task_of(*sine_samples(20)))
        assert DataFeature.SAMPLES in fingerprint
        assert not fingerprint.group("measurement") and not fingerprint.group("pod")

    def test_the_samples_used_are_reported_last(self, linear):
        assert linear.names[-4:] == tuple(name.value for name in MeasurementFeature)
        assert linear[MeasurementFeature.SAMPLES] == 100
        assert linear.feature(MeasurementFeature.SAMPLES).why == (
            "f: 100 of 400; u: 100 of 400; 100 paired instances; drawn with seed 0"
        )

    def test_fewer_samples_than_asked_for(self):
        found = measured(*sine_samples(30), samples=500)
        assert found[MeasurementFeature.SAMPLES] == 30
        assert "f: 30 of 30; u: 30 of 30" in found.feature(MeasurementFeature.SAMPLES).why

    def test_every_measure_runs_by_default(self, linear):
        assert linear[MeasurementFeature.MEASURES] == tuple(sorted(Measure.registry))
        assert linear[MeasurementFeature.SKIPPED] == ()

    def test_the_user_chooses_the_measures(self):
        found = measured(*sine_samples(50), measures=[PodSpectrum])
        assert found[MeasurementFeature.MEASURES] == ("PodSpectrum",)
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
            Measurement(**options)

    def test_a_task_without_samples(self):
        task = Problem([], functions=[f, u]).task(unknowns=[u], given={f: None})
        found = Fingerprint.of(task, Measurement())
        assert found[MeasurementFeature.SAMPLES] == 0
        assert found[MeasurementFeature.SKIPPED] == tuple(sorted(Measure.registry))

    def test_the_same_seed_draws_the_same_samples(self):
        task = task_of(*sine_samples(300))
        first = Fingerprint.of(task, Measurement(seed=3))
        assert first == Fingerprint.of(task, Measurement(seed=3))

    def test_inputs_and_outputs_draw_the_same_samples(self):
        values = SampledValues.draw(task_of(*sine_samples(300)), 20, seed=5)
        assert values.unpaired is None
        assert len({function.entries for function in values.functions}) == 1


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
        assert found[MeasurementFeature.SKIPPED] == (
            "IntrinsicDimension",
            "LearningCurve",
            "Linearity",
        )
        assert "needs 10 or more" in found.feature(MeasurementFeature.SKIPPED).why

    def test_values_that_are_not_finite(self):
        inputs, outputs = sine_samples(20)
        inputs[0, 0] = np.nan
        found = measured(inputs, outputs)
        assert found[ValueFeature.FINITE] is False
        assert PodFeature.INPUTS_MODES not in found and PodFeature.OUTPUTS_MODES in found
        assert "PodSpectrum: f: needs finite values" in (
            found.feature(MeasurementFeature.SKIPPED).why
        )

    def test_a_constant_input(self):
        _, outputs = sine_samples(20)
        found = measured(np.ones((20, 64)), outputs, measures=[])
        assert found[MeasurementFeature.MEASURES] == ()
        found = measured(np.ones((20, 64)), outputs)
        assert found[ValueFeature.CONSTANT] == 1


class TestLayouts:
    def test_fixed_points_of_a_cloud_have_pod_modes_but_no_spectrum(self):
        Omega = domain(PointCloud(x, np.random.default_rng(0).random((40, 2))))
        rng = np.random.default_rng(1)
        B = BatchAxes(None)
        task = learned(
            {g: stored(rng.normal(size=(30, 40)), B, on=Omega)},
            {w: stored(rng.normal(size=(30, 40)), B, on=Omega)},
        )
        found = Fingerprint.of(task, Measurement())
        assert PodFeature.OUTPUTS_MODES in found
        assert "FourierSpectrum" in found[MeasurementFeature.SKIPPED]
        assert "meshes and point clouds" in found.feature(MeasurementFeature.SKIPPED).why

    def test_points_that_change_between_samples(self):
        clouds = [np.zeros(n) + n for n in [30, 40] * 10]
        found = Fingerprint.of(paired({g: clouds}, {w: clouds}), Measurement())
        assert found[MeasurementFeature.MEASURES] == ("ValueRanges",)
        assert (
            "Linearity: g, w: needs the same points in every sample"
            in found.feature(MeasurementFeature.SKIPPED).why
        )

    def test_a_vector_field_has_its_components_last(self):
        v = FunctionSymbol(Variable("v", dim=2), s)
        B = BatchAxes(None)
        task = learned(
            {f: stored(np.zeros((4, 16)), B)},
            {v: ArrayData(np.zeros((4, 16, 2)), batch=B)},
        )
        values = SampledValues.draw(task, 10)
        assert [tuple(fn.stacked.shape) for fn in values.functions] == [
            (4, 16, 1),
            (4, 16, 2),
        ]

    def test_axes_of_a_configuration_are_drawn_in_the_order_of_the_inputs(self):
        t = TimeVariable()
        v = FunctionSymbol(Variable("v", dim=2), s * t)
        values = np.random.default_rng(2).normal(size=(6, 2, 5, 16))  # (B, c, t, s)
        times = GridGeometry(t, np.linspace(0.0, 1.0, 5)[:, None])
        B = BatchAxes(None)
        config = DataConfiguration(
            B,
            FeatureAxes(shape=(2,)),
            GeometryAxes(times),
            GeometryAxes(GridGeometry(s, GRID[:16, None])),
        )
        task = learned(
            {f: stored(np.zeros((6, 16)), B)},
            {v: ArrayData(values, config=config)},
        )
        drawn = SampledValues.draw(task, 6).functions[-1]
        assert drawn.grid and tuple(drawn.stacked.shape) == (6, 16, 5, 2)
        assert np.allclose(
            drawn.stacked, values.transpose(0, 3, 2, 1)[[i for (i,) in drawn.entries]]
        )


class TestTasksBeyondLearning:
    def test_a_sweep_with_a_parameter_array(self):
        problem = Problem([], functions=[nu, g])
        B = BatchAxes(None)
        task = problem.task(
            unknowns=[g], given={nu: stored(np.linspace(1.0, 2.0, 30), B)}
        )
        found = Fingerprint.of(task, Measurement())
        assert found[DataFeature.SAMPLES] == 30
        assert found[DataFeature.INPUTS_DISCRETIZATIONS] == ("one value per sample",)
        why = found.feature(MeasurementFeature.SKIPPED).why
        assert "Linearity: no unknown has array observations" in why

    def test_a_sweep_with_observations_pairs_them_with_the_parameter(self):
        values = np.linspace(1.0, 2.0, 30)
        observations = values[:, None] * np.linspace(0.0, 1.0, 12)
        task = paired({nu: values}, {g: observations})
        found = Fingerprint.of(task, Measurement())
        assert found[MappingFeature.LINEAR_SCORE] > 0.999

    def test_observations_of_every_combination_pair_with_both_parameters(self):
        mu = scalar("mu", None)
        cloud = PointCloud(x, np.random.default_rng(1).random((12, 2)))
        nu_values, mu_values = np.linspace(1.0, 2.0, 4), np.linspace(-1.0, 1.0, 3)
        shapes = np.random.default_rng(2).normal(size=(2, 12))
        observations = (
            nu_values[:, None, None] * shapes[0]
            + 2 * mu_values[None, :, None] * shapes[1]
        )
        Bnu, Bmu = BatchAxes(None), BatchAxes(None)
        task = learned(
            {nu: configured(nu_values, Bnu), mu: configured(mu_values, Bmu)},
            {g: configured(observations, Bnu, Bmu, GeometryAxes(cloud))},
        )
        drawn = SampledValues.draw(task, 6, seed=0)
        assert drawn.pairing is not None and drawn.pairing.count == 6
        assert {fn.name: fn.count for fn in drawn.functions}["g"] == 6
        found = Fingerprint.of(task, Measurement(measures=[Linearity]))
        assert found[MeasurementFeature.SAMPLES] == 12
        assert found[MappingFeature.LINEAR_SCORE] > 0.99

    def test_an_inverse_problem_measures_its_observations(self):
        problem = Problem([], functions=[g])
        observations = ArrayData(np.sin(np.linspace(0.0, 3.0, 50))[:, None])
        task = problem.task(unknowns=[g], observed={g: observations})
        found = Fingerprint.of(task, Measurement())
        assert found[MeasurementFeature.SAMPLES] == 1
        assert found[ValueFeature.FINITE] is True
        why = found.feature(MeasurementFeature.SKIPPED).why
        assert "Linearity: no varying given function has array data" in why


class TestBackends:
    def test_torch_data_is_measured_by_torch(self):
        inputs, outputs = sine_samples(200)
        numpy = measured(inputs, outputs)
        torched = measured(torch.tensor(inputs), torch.tensor(outputs))
        assert torched[MeasurementFeature.BACKEND] == "TorchBackend"
        for feature in numpy:
            if feature.group in ("values", "pod", "fourier", "noise", "mapping"):
                assert torched[feature.name] == pytest.approx(feature.value, abs=1e-3)

    def test_the_backend_can_be_chosen(self):
        inputs, outputs = sine_samples(50)
        found = measured(torch.tensor(inputs), outputs, backend=NumPyBackend)
        assert found[MeasurementFeature.BACKEND] == "NumPyBackend"

    def test_mixed_backends_are_measured_by_numpy(self, caplog):
        inputs, outputs = sine_samples(50)
        found = measured(torch.tensor(inputs), outputs, measures=[PodSpectrum])
        assert found[MeasurementFeature.BACKEND] == "NumPyBackend"
        assert "several backends (NumPyBackend, TorchBackend)" in caplog.text


class TestNewMeasures:
    @pytest.mark.usefixtures("registry")
    def test_a_measure_cannot_take_the_name_of_an_extractor(self):
        with pytest.raises(FeatureError, match="other extractors produce"):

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
                yield LargestFeature.VALUE.feature(largest)

        inputs, outputs = sine_samples(20)
        found = measured(inputs, 2 * outputs + 5, measures=[Largest])
        assert found[LargestFeature.VALUE] == pytest.approx(np.max(2 * outputs + 5))
        assert found[MeasurementFeature.MEASURES] == ("Largest",)
