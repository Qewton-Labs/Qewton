"""Conditions, approaches and recommendations."""

# pylint: disable=invalid-name  # names mirror the notation: Omega
import numpy as np
import pytest

import qewton.equations as eq
from qewton.equations import fixtures
from qewton.equations import BatchMode, TaskKind
from qewton.fingerprint import (
    AllOf,
    AnyOf,
    Approach,
    AtLeast,
    AtMost,
    Combination,
    DataAnalysis,
    DataDrivenDeepOnet,
    DataFeature,
    EquationFeature,
    Excludes,
    Family,
    Fingerprint,
    FiniteElements,
    Fit,
    FNOApproach,
    FourierFeature,
    GeometryFeature,
    Has,
    Higher,
    Includes,
    Is,
    Lower,
    MappingFeature,
    Nonlinearity,
    Not,
    OneOf,
    Outcome,
    PCANetApproach,
    PhysicsInformedDeepOnet,
    PinnWithFcn,
    PodFeature,
    Setting,
    TaskFeature,
    ValueFeature,
    When,
    recommend,
)

x = eq.Variable("x", dim=2)


def by_name(problem, *names):
    return [s for s in problem.symbols() if s.name in names]


def poisson_task(**roles):
    problem = fixtures.poisson()
    roles = {key: by_name(problem, *value) for key, value in roles.items()}
    return problem.task(unknown=by_name(problem, "u"), **roles)


def grid_learning():
    f = eq.FunctionSymbol(eq.Variable("f", dim=1), x)
    u = eq.FunctionSymbol(eq.Variable("u", dim=1), x)
    return eq.learn(
        inputs={f: np.zeros((500, 16, 16))}, outputs={u: np.zeros((500, 16, 16))}
    )


FINGERPRINT = Fingerprint(
    (
        TaskFeature.KIND.feature(TaskKind.FORWARD),
        TaskFeature.EQUATIONS.feature(True),
        EquationFeature.SPACE_ORDER.feature(2),
        EquationFeature.PDE_TYPES.feature({"elliptic"}),
    )
)


class TestConditions:
    @pytest.mark.parametrize(
        ("condition", "holds"),
        [
            (Is(TaskFeature.KIND, TaskKind.FORWARD), True),
            (Is(TaskFeature.KIND, "forward solve"), True),
            (Is(TaskFeature.EQUATIONS, False), False),
            (Has(TaskFeature.EQUATIONS), True),
            (AtLeast(EquationFeature.SPACE_ORDER, 2), True),
            (AtMost(EquationFeature.SPACE_ORDER, 1), False),
            (OneOf(TaskFeature.KIND, (TaskKind.INVERSE, TaskKind.FORWARD)), True),
            (Includes(EquationFeature.PDE_TYPES, "elliptic"), True),
            (Excludes(EquationFeature.PDE_TYPES, "elliptic"), False),
            (
                Is(TaskFeature.EQUATIONS, True) & AtMost(EquationFeature.SPACE_ORDER, 2),
                True,
            ),
            (
                Is(TaskFeature.EQUATIONS, False)
                | AtLeast(EquationFeature.SPACE_ORDER, 2),
                True,
            ),
            (~Is(TaskFeature.EQUATIONS, False), True),
            (
                When(AtMost(EquationFeature.SPACE_ORDER, 2), Has(TaskFeature.EQUATIONS)),
                True,
            ),
            (
                When(AtMost(EquationFeature.SPACE_ORDER, 1), Has(TaskFeature.EQUATIONS)),
                False,
            ),
        ],
    )
    def test_conditions_check_the_stored_values(self, condition, holds):
        assert condition.check(FINGERPRINT).holds is holds

    def test_a_check_says_why(self):
        check = AtLeast(EquationFeature.SPACE_ORDER, 4).check(FINGERPRINT)
        assert check.reason == "equations.space_order is 2, needs at least 4"
        assert Is(TaskFeature.EQUATIONS, True).check(FINGERPRINT).reason == (
            "task.equations is True"
        )

    @pytest.mark.parametrize(
        ("make", "error", "message"),
        [
            (lambda: AtLeast(TaskFeature.EQUATIONS, 1), TypeError, "float, int"),
            (lambda: Is(EquationFeature.PDE_TYPES, "elliptic"), TypeError, "categories"),
            (lambda: Includes(TaskFeature.KIND, "forward solve"), TypeError, "category"),
            (lambda: Is(TaskFeature.KIND, "forwards"), ValueError, "cannot be"),
            (
                lambda: Includes(EquationFeature.PDE_TYPES, "eliptic"),
                ValueError,
                "values",
            ),
            (lambda: Has("task.kind"), TypeError, "FeatureName"),
        ],
    )
    def test_a_condition_is_checked_against_its_feature(self, make, error, message):
        with pytest.raises(error, match=message):
            make()

    def test_an_unknown_feature_fails_every_condition(self):
        for condition in (
            Has(DataFeature.SAMPLES),
            Not(Has(DataFeature.SAMPLES)),
            AnyOf((Has(DataFeature.SAMPLES),)),
            AllOf((Has(DataFeature.SAMPLES),)),
        ):
            check = condition.check(FINGERPRINT)
            assert not check and "data.samples is not known" in check.reason

    def test_when_gives_no_evidence_where_it_does_not_apply(self):
        order = AtMost(EquationFeature.SPACE_ORDER, 1)
        for scope in (Is(TaskFeature.EQUATIONS, False), Has(DataFeature.SAMPLES)):
            check = When(order, scope).check(FINGERPRINT)
            assert not check.known and check.evidence == 0
            assert check.reason.startswith("does not apply: ")
        check = When(order, Has(TaskFeature.EQUATIONS)).check(FINGERPRINT)
        assert check.reason == (
            "task.equations is True: equations.space_order is 2, needs at most 1"
        )

    def test_the_weight_of_when_is_set_on_it(self):
        with pytest.raises(ValueError, match="weight on the When"):
            When(Has(TaskFeature.EQUATIONS, weight=2), Has(TaskFeature.EQUATIONS))


@pytest.fixture(name="registry")
def fixture_registry():
    """Restores the approach registry after a test registers its own."""
    saved = dict(Approach.registry)
    yield Approach.registry
    Approach.registry.clear()
    Approach.registry.update(saved)


class TestApproaches:
    def test_an_approach_registers_and_is_recommended(self, registry):
        class Spectral(Approach):
            title = "Spectral method"
            family = Family.CLASSICAL
            requires = (Is(TaskFeature.EQUATIONS, True),)
            prefers = (Is(TaskFeature.KIND, TaskKind.FORWARD),)

        assert registry["Spectral"] is Spectral
        assessment = recommend(poisson_task()).of(Spectral)
        assert assessment.fit is Fit.SUITABLE and assessment.score == 1

    def test_a_subclass_replaces_a_built_in_approach(self, registry):
        class StrictFem(FiniteElements):
            prefers = FiniteElements.prefers + (AtMost(EquationFeature.SPACE_ORDER, 1),)

        assert "FiniteElements" not in registry and registry["StrictFem"] is StrictFem
        assessment = recommend(poisson_task()).of(StrictFem)
        assert assessment.fit is Fit.SUITABLE
        assert assessment.preferences[-1].points == -1 and assessment.score == 7

    @pytest.mark.usefixtures("registry")
    def test_an_approach_needs_a_title_and_a_family(self):
        with pytest.raises(TypeError, match="needs a `title`"):

            class Untitled(Approach):  # pylint: disable=unused-variable
                family = Family.CLASSICAL

        with pytest.raises(TypeError, match="needs a `family`"):

            class Familyless(Approach):  # pylint: disable=unused-variable
                title = "No family"

        with pytest.raises(TypeError, match="must hold Conditions"):

            class Stringly(Approach):  # pylint: disable=unused-variable
                title = "Strings"
                family = Family.CLASSICAL
                requires = ("task.equations",)


class TestRecommend:
    def test_a_forward_solve(self):
        found = recommend(poisson_task())
        assert {a.approach for a in found.best} == {FiniteElements, PinnWithFcn}
        assert found.of(DataDrivenDeepOnet).fit is Fit.UNSUITABLE
        assert found.of(PhysicsInformedDeepOnet).fit is Fit.UNSUITABLE

    def test_a_parameter_sweep(self):
        found = recommend(poisson_task(varying=("nu",)))
        assert [a.approach for a in found.best[:2]] == [
            FiniteElements,
            PhysicsInformedDeepOnet,
        ]
        assert found.of(PhysicsInformedDeepOnet).score == 5
        pinn = found.of(PinnWithFcn)
        assert pinn.fit is Fit.SUITABLE and pinn.preferences[0].points == -3
        assert {a.approach for a in found.assessments[-3:]} == {
            DataDrivenDeepOnet,
            PCANetApproach,
            FNOApproach,
        }

    def test_learning_from_data_without_an_analysis(self):
        found = recommend(grid_learning())
        assert [a.approach for a in found.best] == [DataDrivenDeepOnet, PCANetApproach]
        pca = found.of(PCANetApproach)
        assert pca.known == 1 and "?  pod.outputs.rank_share is not known" in str(pca)

    def test_few_samples_lower_the_score_of_a_deeponet(self):
        f = eq.FunctionSymbol(eq.Variable("f", dim=1), x)
        u = eq.FunctionSymbol(eq.Variable("u", dim=1), x)
        task = eq.learn(inputs={f: np.zeros((20, 8))}, outputs={u: np.zeros((20, 8))})
        assessment = recommend(task).of(DataDrivenDeepOnet)
        assert assessment.fit is Fit.SUITABLE
        assert assessment.preferences[0].points == -1
        assert "-1.0  data.samples is 20 (good at 1000 or more" in str(assessment)

    @pytest.mark.parametrize(("dim", "difference"), [(2, 4), (3, 8)])
    def test_finite_elements_prefer_inputs_that_leave_the_matrix_unchanged(
        self, dim, difference
    ):
        def score(mode):
            fingerprint = Fingerprint(
                (
                    TaskFeature.OBSERVED.feature(0),
                    EquationFeature.BATCH_MODES.feature({mode}),
                    GeometryFeature.DIM.feature(dim),
                )
            )
            return FiniteElements.assess(fingerprint).score

        source = score(BatchMode.SOURCE_ONLY)
        assert source - score(BatchMode.OPERATOR_NONLINEAR) == difference
        assert source - score(BatchMode.OPERATOR_AFFINE) == difference

    def test_the_text_lists_the_reasons(self):
        text = str(recommend(poisson_task()))
        assert (
            "Finite elements (FEMBackend) [classical numerics]: suitable, score +8.0 "
            "(6 of 8 preferences known)"
        ) in text
        assert "missing: task.varying is 0, needs at least 1" in text


def settings(approach, *features):
    """The settings `approach` suggests on a fingerprint of `features`, by name."""
    return {s.name: s.value for s in approach.settings(Fingerprint(features))}


class TestSettings:
    @pytest.mark.parametrize(
        ("score", "level"),
        [
            (1.0, Nonlinearity.LINEAR),
            (0.95, Nonlinearity.WEAK),
            (0.7, Nonlinearity.MODERATE),
            (-0.2, Nonlinearity.STRONG),
        ],
    )
    def test_the_nonlinearity_reads_the_linear_fit(self, score, level):
        fingerprint = Fingerprint((MappingFeature.LINEAR_SCORE.feature(score),))
        assert Nonlinearity.of(fingerprint)[0] is level

    @pytest.mark.parametrize(
        ("mode", "level"),
        [
            (BatchMode.SOURCE_ONLY, Nonlinearity.LINEAR),
            (BatchMode.OPERATOR_AFFINE, Nonlinearity.MODERATE),
        ],
    )
    def test_linear_equations_with_inputs_in_the_source_give_a_linear_map(
        self, mode, level
    ):
        fingerprint = Fingerprint(
            (
                EquationFeature.LINEAR.feature(True),
                EquationFeature.BATCH_MODES.feature({mode}),
            )
        )
        assert Nonlinearity.of(fingerprint)[0] is level

    def test_pca_net_reads_its_modes_and_layers(self):
        found = settings(
            PCANetApproach,
            PodFeature.INPUTS_MODES.feature(10),
            PodFeature.OUTPUTS_MODES.feature(20),
            DataFeature.SAMPLES.feature(30),
            MappingFeature.LINEAR_SCORE.feature(0.95),
            ValueFeature.SCALE_RATIO.feature(2.0),
        )
        assert found == {
            "pca_n_input": 10,
            "pca_n_output": 30,
            "fcn_hidden_layers": 2,
            "fcn_hidden_neurons": 128,
            "normalize_data": False,
        }

    def test_pca_net_without_an_analysis(self):
        found = settings(PCANetApproach, DataFeature.SAMPLES.feature(30))
        assert found["pca_n_input"] is None and found["fcn_hidden_neurons"] is None
        assert found["fcn_hidden_layers"] == 3 and found["normalize_data"] is True

    def test_fno_counts_the_modes_with_both_signs(self):
        dim = GeometryFeature.DIM.feature(2)
        found = settings(
            FNOApproach,
            FourierFeature.INPUTS_MODES.feature(5),
            FourierFeature.OUTPUTS_MODES.feature(8),
            dim,
        )
        assert found["n_modes"] == (16, 16) and found["n_layers"] == 4
        assert settings(FNOApproach, dim)["n_modes"] is None

    @pytest.mark.parametrize(
        ("dim", "time", "linear", "expected"),
        [
            (1, False, True, (4, 32, 100, 1)),
            (2, True, False, (6, 96, 100_000, 10_000)),
        ],
    )
    def test_pinn_settings_grow_with_the_coordinates(self, dim, time, linear, expected):
        found = settings(
            PinnWithFcn,
            GeometryFeature.DIM.feature(dim),
            TaskFeature.TIME_DEPENDENT.feature(time),
            EquationFeature.LINEAR.feature(linear),
            EquationFeature.SPACE_ORDER.feature(2),
        )
        assert found["activation"].__name__ == "Tanh"
        assert (
            found["n_hidden_layers"],
            found["hidden_neurons"],
            found["points per bulk equation"],
            found["points per condition"],
        ) == expected

    def test_only_a_suitable_approach_suggests_settings(self):
        found = recommend(poisson_task())
        assert not found.of(PCANetApproach).settings
        pinn = found.of(PinnWithFcn)
        assert pinn.settings and "  settings:\n    activation = Tanh" in str(pinn)

    def test_a_setting_prints_its_value_and_why(self):
        assert str(Setting("n_layers", 4, "a guess")) == "n_layers = 4  (a guess)"
        unknown = Setting.unknown("n_modes", FourierFeature.OUTPUTS_MODES)
        assert str(unknown) == "n_modes = ?  (fourier.outputs.modes is not known)"


def sine_learning(count, modes, seed=0):
    """Learning on a 1D grid of 64 points: inputs of `modes` sine modes, and outputs
    a linear map of them."""
    s = eq.Variable("s", dim=1)
    f = eq.FunctionSymbol(eq.Variable("f", dim=1), s)
    u = eq.FunctionSymbol(eq.Variable("u", dim=1), s)
    grid = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    weights = np.random.default_rng(seed).normal(size=(count, modes))
    inputs = sum(weights[:, [k]] * np.sin((k + 1) * grid) for k in range(modes))
    outputs = sum(
        weights[:, [k]] / (k + 1) * np.cos((k + 1) * grid) for k in range(modes)
    )
    return eq.learn(inputs={f: inputs}, outputs={u: outputs})


class TestMeasuredRanking:
    def test_a_fast_pod_decay_ranks_pca_net_first(self):
        found = recommend(sine_learning(400, 3), analysis=DataAnalysis())
        assert found.best[0].approach is PCANetApproach
        assert found.of(PCANetApproach).known == 5

    def test_fields_of_high_rank_rank_pca_net_lower(self):
        found = recommend(sine_learning(400, 30), analysis=DataAnalysis())
        pca = found.of(PCANetApproach)
        assert pca.fit is Fit.SUITABLE and pca.preferences[0].points < 0
        assert found.best[0].approach is DataDrivenDeepOnet


GRADED = Fingerprint(
    (
        PodFeature.OUTPUTS_RANK_SHARE.feature(0.1),
        MappingFeature.LINEAR_SCORE.feature(0.75),
        DataFeature.SAMPLES.feature(200),
    )
)


class TestGraded:
    @pytest.mark.parametrize(
        ("condition", "evidence"),
        [
            (Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.1, bad=0.5), 1.0),
            (Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.01, bad=0.1), -1.0),
            (Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.0, bad=0.2), 0.0),
            (Higher(MappingFeature.LINEAR_SCORE, good=1.0, bad=0.5), 0.0),
            (Higher(MappingFeature.LINEAR_SCORE, good=0.9, bad=0.4), 0.4),
            (Higher(DataFeature.SAMPLES, good=2000, bad=20), 0.0),
            (Higher(DataFeature.SAMPLES, good=380, bad=20, log=False), 0.0),
        ],
    )
    def test_the_evidence_runs_from_bad_to_good(self, condition, evidence):
        check = condition.check(GRADED)
        assert check.evidence == pytest.approx(evidence)
        assert check.holds is (evidence > 0)

    def test_a_check_says_where_the_value_lies(self):
        check = Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.05, bad=0.5).check(GRADED)
        assert check.reason == (
            "pod.outputs.rank_share is 0.1 (good at 0.05 or less, bad at 0.5 or more)"
        )

    def test_conditions_that_hold_or_not_give_full_evidence(self):
        assert Is(DataFeature.SAMPLES, 200).check(GRADED).evidence == 1
        assert (~Is(DataFeature.SAMPLES, 200)).check(GRADED).evidence == -1

    def test_an_unknown_feature_gives_no_evidence(self):
        check = Higher(DataFeature.BYTES, good=10, bad=1).check(GRADED)
        assert not check.known and not check and check.evidence == 0

    def test_a_check_has_an_outcome(self):
        assert Is(DataFeature.SAMPLES, 200).check(GRADED).outcome is Outcome.HOLDS
        assert Is(DataFeature.SAMPLES, 1).check(GRADED).outcome is Outcome.FAILS
        assert Has(DataFeature.BYTES).check(GRADED).outcome is Outcome.UNKNOWN

    def test_a_combination_needs_its_own_check(self):
        parts = (Has(DataFeature.BYTES),)
        with pytest.raises(TypeError, match="abstract"):
            Combination(parts)  # pylint: disable=abstract-class-instantiated

    def test_combinations_decide_from_their_known_parts(self):
        unknown = Has(DataFeature.BYTES)
        assert AnyOf((Is(DataFeature.SAMPLES, 200), unknown)).check(GRADED)
        failed = AllOf((Is(DataFeature.SAMPLES, 1), unknown)).check(GRADED)
        assert failed.known and failed.evidence == -1
        graded = AllOf(
            (
                Higher(MappingFeature.LINEAR_SCORE, good=0.9, bad=0.4),
                Is(DataFeature.SAMPLES, 200),
            )
        )
        assert graded.graded and graded.check(GRADED).evidence == pytest.approx(0.4)

    @pytest.mark.parametrize(
        ("make", "error", "message"),
        [
            (
                lambda: Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.5, bad=0.1),
                ValueError,
                "below",
            ),
            (
                lambda: Higher(MappingFeature.LINEAR_SCORE, good=0.1, bad=0.5),
                ValueError,
                "above",
            ),
            (lambda: Lower(TaskFeature.EQUATIONS, good=0, bad=1), TypeError, "float"),
            (
                lambda: Higher(DataFeature.SAMPLES, good=10, bad=0, log=True),
                ValueError,
                "positive",
            ),
            (lambda: Is(DataFeature.SAMPLES, 1, weight=0), ValueError, "positive"),
            (lambda: Is(DataFeature.SAMPLES, 1, weight=True), ValueError, "positive"),
            (
                lambda: AllOf((Is(DataFeature.SAMPLES, 1, weight=2),)),
                ValueError,
                "on the AllOf",
            ),
        ],
    )
    def test_invalid_graded_and_weighted_conditions(self, make, error, message):
        with pytest.raises(error, match=message):
            make()

    def test_not_keeps_the_weight(self):
        assert (~Is(DataFeature.SAMPLES, 1, weight=3)).weight == 3

    @pytest.mark.usefixtures("registry")
    @pytest.mark.parametrize(
        "requirement",
        [
            Higher(DataFeature.SAMPLES, good=100, bad=10),
            Is(DataFeature.SAMPLES, 1, weight=2),
        ],
    )
    def test_requirements_are_neither_graded_nor_weighted(self, requirement):
        with pytest.raises(TypeError, match="neither graded nor weighted"):

            class Graded(Approach):  # pylint: disable=unused-variable
                title = "Graded"
                family = Family.CLASSICAL
                requires = (requirement,)

    def test_the_score_sums_weight_times_evidence(self, registry):
        class Weighted(Approach):
            title = "Weighted"
            family = Family.REGRESSION
            prefers = (
                Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.05, bad=0.5, weight=3),
                Higher(MappingFeature.LINEAR_SCORE, good=0.9, bad=0.4, weight=2),
                Is(DataFeature.IN_MEMORY, True, weight=5),
            )

        assessment = Weighted.assess(GRADED)
        assert registry["Weighted"] is Weighted
        evidence = 2 * np.log(0.5 / 0.1) / np.log(0.5 / 0.05) - 1
        assert assessment.score == pytest.approx(3 * evidence + 2 * 0.4)
        assert assessment.known == 2
