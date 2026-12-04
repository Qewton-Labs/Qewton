"""Conditions, approaches and recommendations."""

# pylint: disable=invalid-name  # names mirror the notation: Omega
import numpy as np
import pytest

import qewton.equations as eq
from qewton.equations import fixtures
from qewton.equations.model.task import TaskKind
from qewton.fingerprint import (
    AllOf,
    AnyOf,
    Approach,
    AtLeast,
    AtMost,
    DataDrivenDeepOnet,
    DataFeature,
    EquationFeature,
    Excludes,
    Family,
    Feature,
    Fingerprint,
    FiniteElements,
    Fit,
    Has,
    Includes,
    Is,
    Not,
    OneOf,
    PhysicsInformedDeepOnet,
    PinnWithFcn,
    TaskFeature,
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
        Feature.of(TaskFeature.KIND, TaskKind.FORWARD),
        Feature.of(TaskFeature.EQUATIONS, True),
        Feature.of(EquationFeature.SPACE_ORDER, 2),
        Feature.of(EquationFeature.PDE_TYPES, {"elliptic"}),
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

    def test_an_unknown_feature_fails_every_condition(self):
        for condition in (
            Has(DataFeature.SAMPLES),
            Not(Has(DataFeature.SAMPLES)),
            AnyOf((Has(DataFeature.SAMPLES),)),
            AllOf((Has(DataFeature.SAMPLES),)),
        ):
            check = condition.check(FINGERPRINT)
            assert not check and "data.samples is not known" in check.reason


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
        assert recommend(poisson_task()).of(Spectral).fit is Fit.GOOD

    def test_a_subclass_replaces_a_built_in_approach(self, registry):
        class StrictFem(FiniteElements):
            prefers = FiniteElements.prefers + (AtMost(EquationFeature.SPACE_ORDER, 1),)

        assert "FiniteElements" not in registry and registry["StrictFem"] is StrictFem
        assert recommend(poisson_task()).of(StrictFem).fit is Fit.POSSIBLE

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
        assert found.of(PhysicsInformedDeepOnet).fit is Fit.GOOD
        assert found.of(PinnWithFcn).fit is Fit.POSSIBLE
        assert found.assessments[-1].approach is DataDrivenDeepOnet

    def test_learning_from_data(self):
        found = recommend(grid_learning())
        assert [a.approach for a in found.best] == [DataDrivenDeepOnet]
        assert found.of(DataDrivenDeepOnet).fit is Fit.GOOD

    def test_few_samples_make_a_deeponet_possible_only(self):
        f = eq.FunctionSymbol(eq.Variable("f", dim=1), x)
        u = eq.FunctionSymbol(eq.Variable("u", dim=1), x)
        task = eq.learn(inputs={f: np.zeros((20, 8))}, outputs={u: np.zeros((20, 8))})
        assessment = recommend(task).of(DataDrivenDeepOnet)
        assert assessment.fit is Fit.POSSIBLE
        assert "data.samples is 20, needs at least 100" in str(assessment)

    def test_the_text_lists_the_reasons(self):
        text = str(recommend(poisson_task()))
        assert "Finite elements (FEMBackend) [classical numerics]: good fit" in text
        assert "missing: task.varying is 0, needs at least 1" in text
