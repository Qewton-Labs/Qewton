"""Conditions, approaches and recommendations."""

# pylint: disable=missing-function-docstring
import numpy as np
import pytest

from qewton.config.axes import BatchAxes
from qewton.config.variables import Variable
from qewton.problems.equations import (
    BatchKind,
    BatchMode,
    Direction,
    FunctionSymbol,
    PdeType,
)
from qewton.problems.equations.tests.catalog import (
    CASES,
    data_only,
    drawn_coefficient,
    heat,
    poisson,
)
from qewton.problems.fingerprint.tests.arrays import paired
from qewton.problems.fingerprint import (
    AllOf,
    AnyOf,
    Approach,
    AtLeast,
    AtMost,
    Combination,
    DataDrivenDeepOnet,
    DataFeature,
    EquationFeature,
    Excludes,
    Family,
    FeatureError,
    Fingerprint,
    FiniteElements,
    Fit,
    FNOApproach,
    GeometryFeature,
    Has,
    Higher,
    Includes,
    Is,
    Lower,
    MappingFeature,
    Measurement,
    Not,
    OneOf,
    Outcome,
    PCANetApproach,
    PhysicsInformedDeepOnet,
    PinnWithFcn,
    PodFeature,
    TaskFeature,
    When,
    recommend,
)

s = Variable("s", dim=1)
f = FunctionSymbol(Variable("f", dim=1), s)
u = FunctionSymbol(Variable("u", dim=1), s)
GRID = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)


def learning(inputs: np.ndarray, outputs: np.ndarray):
    """u learned from f, both on a 1D grid, from paired samples."""
    return paired({f: inputs}, {u: outputs})


def sine_learning(count: int, modes: int, seed: int = 0):
    """Inputs of `modes` sine modes on 64 points, and outputs a linear map of them."""
    weights = np.random.default_rng(seed).normal(size=(count, modes))
    inputs = sum(weights[:, [k]] * np.sin((k + 1) * GRID) for k in range(modes))
    outputs = sum(
        weights[:, [k]] / (k + 1) * np.cos((k + 1) * GRID) for k in range(modes)
    )
    return learning(inputs, outputs)


FINGERPRINT = Fingerprint(
    (
        TaskFeature.DIRECTION.feature(Direction.FORWARD),
        TaskFeature.EQUATIONS.feature(True),
        EquationFeature.SPACE_ORDER.feature(2),
        EquationFeature.PDE_TYPES.feature({PdeType.ELLIPTIC}),
    )
)


class TestConditions:
    @pytest.mark.parametrize(
        ("condition", "holds"),
        [
            (Is(TaskFeature.DIRECTION, Direction.FORWARD), True),
            (Is(TaskFeature.DIRECTION, "forward"), True),
            (Is(TaskFeature.EQUATIONS, False), False),
            (Has(TaskFeature.EQUATIONS), True),
            (AtLeast(EquationFeature.SPACE_ORDER, 2), True),
            (AtMost(EquationFeature.SPACE_ORDER, 1), False),
            (OneOf(TaskFeature.DIRECTION, (Direction.INVERSE, Direction.FORWARD)), True),
            (Includes(EquationFeature.PDE_TYPES, PdeType.ELLIPTIC), True),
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
        held = Is(TaskFeature.EQUATIONS, True).check(FINGERPRINT)
        assert held.reason == "task.equations is True"

    @pytest.mark.parametrize(
        ("make", "error", "message"),
        [
            (lambda: AtLeast(TaskFeature.EQUATIONS, 1), TypeError, "float, int"),
            (lambda: Is(EquationFeature.PDE_TYPES, "elliptic"), TypeError, "categories"),
            (lambda: Includes(TaskFeature.DIRECTION, "forward"), TypeError, "category"),
            (lambda: Is(TaskFeature.DIRECTION, "forwards"), FeatureError, "cannot be"),
            (
                lambda: Includes(EquationFeature.PDE_TYPES, "eliptic"),
                FeatureError,
                "its values are",
            ),
            (lambda: Has("task.direction"), TypeError, "FeatureName"),
        ],
    )
    def test_a_condition_is_checked_against_its_feature(self, make, error, message):
        with pytest.raises(error, match=message):
            make()

    def test_a_feature_that_is_not_known_fails_every_condition(self):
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

    def test_a_feature_that_is_not_known_gives_no_evidence(self):
        check = Higher(DataFeature.POINTS_MAX, good=10, bad=1).check(GRADED)
        assert not check.known and not check and check.evidence == 0

    def test_a_check_has_an_outcome(self):
        assert Is(DataFeature.SAMPLES, 200).check(GRADED).outcome is Outcome.HOLDS
        assert Is(DataFeature.SAMPLES, 1).check(GRADED).outcome is Outcome.FAILS
        assert Has(DataFeature.POINTS_MAX).check(GRADED).outcome is Outcome.UNKNOWN

    def test_a_combination_needs_its_own_check(self):
        parts = (Has(DataFeature.POINTS_MAX),)
        with pytest.raises(TypeError, match="abstract"):
            Combination(parts)  # pylint: disable=abstract-class-instantiated

    def test_combinations_decide_from_their_known_parts(self):
        unknown = Has(DataFeature.POINTS_MAX)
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
            (lambda: Is(DataFeature.SAMPLES, 1, weight=True), ValueError, "a number"),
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
            prefers = (Is(TaskFeature.DIRECTION, Direction.FORWARD),)

        assert registry["Spectral"] is Spectral
        assessment = recommend(poisson()).of(Spectral)
        assert assessment.fit is Fit.SUITABLE and assessment.score == 1

    def test_a_subclass_replaces_a_built_in_approach(self, registry):
        class StrictFem(FiniteElements):
            prefers = FiniteElements.prefers + (AtMost(EquationFeature.SPACE_ORDER, 1),)

        assert "FiniteElements" not in registry and registry["StrictFem"] is StrictFem
        assessment = recommend(poisson()).of(StrictFem)
        assert assessment.fit is Fit.SUITABLE
        assert assessment.preferences[-1].points == -1 and assessment.score == 9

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


def best(task, measurement=None) -> list[type[Approach]]:
    return [a.approach for a in recommend(task, measurement).best]


class TestRecommend:
    def test_a_forward_solve(self):
        found = recommend(poisson())
        assert best(poisson()) == [FiniteElements, PinnWithFcn]
        for approach in (DataDrivenDeepOnet, PhysicsInformedDeepOnet, PCANetApproach):
            assert found.of(approach).fit is Fit.UNSUITABLE

    def test_an_inverse_problem(self):
        assert best(heat(unknown=("nu",), observed=True)) == [PinnWithFcn, FiniteElements]

    def test_a_parameter_study(self):
        found = recommend(drawn_coefficient())
        assert best(drawn_coefficient())[:2] == [FiniteElements, PhysicsInformedDeepOnet]
        pinn = found.of(PinnWithFcn)
        assert pinn.fit is Fit.SUITABLE and pinn.preferences[0].points == -3

    def test_learning_from_data_on_a_mesh_rules_out_the_fno(self):
        found = recommend(data_only())
        assert best(data_only()) == [DataDrivenDeepOnet, PCANetApproach]
        assert "missing: data.outputs.discretizations is {mesh}" in str(
            found.of(FNOApproach)
        )

    def test_learning_without_a_measurement(self):
        found = recommend(sine_learning(500, 3))
        pca = found.of(PCANetApproach)
        assert pca.fit is Fit.SUITABLE and pca.known == 1
        assert "?  pod.outputs.rank_share is not known" in str(pca)
        assert found.of(FNOApproach).fit is Fit.SUITABLE

    def test_few_samples_lower_the_score_of_a_deeponet(self):
        assessment = recommend(learning(np.zeros((20, 8)), np.zeros((20, 8)))).of(
            DataDrivenDeepOnet
        )
        assert assessment.fit is Fit.SUITABLE and assessment.preferences[0].points == -1
        assert "-1.0  data.samples is 20 (good at 1000 or more" in str(assessment)

    @pytest.mark.parametrize(("dim", "difference"), [(2, 2), (3, 4)])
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

        source = score(BatchMode.SOURCE)
        assert source - score(BatchMode.OPERATOR_LINEAR) == 2 * difference
        assert source - score(BatchMode.OPERATOR_NONLINEAR) == 2 * difference

    def test_a_fingerprint_is_measured_already(self):
        with pytest.raises(ValueError, match="pass the task"):
            recommend(Fingerprint.of(poisson()), Measurement())

    def test_the_text_lists_the_reasons(self):
        text = str(recommend(poisson()))
        assert (
            "Finite elements (FEMBackend) [classical numerics]: suitable, score +10.0 "
            "(7 of 8 preferences known)"
        ) in text
        assert "missing: task.varying is 0, needs at least 1" in text
        assert "Measurement:" not in text
        assert "Measurement:" in str(recommend(sine_learning(20, 3), Measurement()))

    def test_the_batch_kind_decides_learning_from_samples(self):
        fingerprint = Fingerprint.of(heat(observed=True, batch=BatchAxes(None)))
        assert fingerprint[TaskFeature.BATCH_KIND] == BatchKind.OPERATOR_LEARNING.value
        assert PhysicsInformedDeepOnet.assess(fingerprint).fit is Fit.SUITABLE


class TestMeasuredRanking:
    def test_a_fast_pod_decay_ranks_pca_net_first(self):
        found = recommend(sine_learning(400, 3), Measurement())
        assert found.best[0].approach is PCANetApproach
        assert found.of(PCANetApproach).known == 5

    def test_fields_of_high_rank_rank_pca_net_lower(self):
        found = recommend(sine_learning(400, 30), Measurement())
        pca = found.of(PCANetApproach)
        assert pca.fit is Fit.SUITABLE and pca.preferences[0].points < 0
        assert found.best.index(pca) > 0


@pytest.mark.parametrize("case", CASES, ids=str)
def test_every_catalog_task_has_a_suitable_approach(case):
    found = recommend(case.build())
    assert found.best and str(found)
