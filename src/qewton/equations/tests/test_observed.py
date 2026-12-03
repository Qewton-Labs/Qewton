"""Data of functions in a task: observations, values, and data given later."""

import numpy as np
import pytest

from qewton.equations import (
    AnalysisContext,
    Category,
    Domain,
    Eq,
    FunctionSymbol,
    FunctionData,
    Problem,
    Slice,
    TaskError,
    TrainingMode,
    Variable,
    dt,
    integral,
    lap,
    suggest,
    training_modes,
)


def heat_problem():
    x, t = Variable("x", dim=2), Variable("t", dim=1)
    u = FunctionSymbol(Variable("u", dim=1), x * t)
    nu = FunctionSymbol(Variable("nu", dim=1), x)
    omega, interval = Domain("Omega", ambient=x), Domain("I", ambient=t)
    bulk, start = omega * interval, omega * Slice(t, 0.0)
    problem = Problem(
        (Eq(dt(u, t) - nu * lap(u, x), 0).on(bulk), Eq(u, 0).on(start)), time=t
    )
    return problem, u, nu, bulk, start


def test_a_task_without_samples_is_physics_informed():
    problem, u, *_ = heat_problem()
    task = problem.task(unknown=[u])
    assert task.observed == {}
    assert training_modes(task) == {u: TrainingMode.PHYSICS_INFORMED}


def test_samples_everywhere_or_on_the_bulk_are_data_driven():
    problem, u, _, bulk, _ = heat_problem()
    for data in (FunctionData(), FunctionData(on=bulk)):
        task = problem.task(unknown={u: data})
        assert training_modes(task)[u] is TrainingMode.DATA_DRIVEN


def test_samples_on_the_initial_slice_only_are_hybrid():
    problem, u, _, _, start = heat_problem()
    task = problem.task(unknown={u: FunctionData(on=start)})
    assert training_modes(task)[u] is TrainingMode.HYBRID


def test_the_task_prints_its_data():
    problem, u, nu, *_ = heat_problem()
    task = problem.task(unknown={u: FunctionData(noisy=True)}, fixed={nu: 2.0})
    text = str(task)
    assert "observed u: values to come, noisy" in text
    assert "data of nu: a value" in text


def test_data_must_lie_on_the_inputs_of_the_function():
    problem, u, *_ = heat_problem()
    s = Variable("s", dim=1)
    with pytest.raises(TaskError, match="not among the function's inputs"):
        problem.task(unknown={u: FunctionData(on=Domain("S", ambient=s))})


def test_function_data_validates_its_arguments():
    with pytest.raises(TypeError, match="must be a set"):
        FunctionData(on="Omega")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="True or False"):
        FunctionData(noisy=1)  # type: ignore[arg-type]


def test_a_plain_forward_task_gets_no_learning_suggestion():
    problem, u, *_ = heat_problem()
    task = problem.task(unknown=[u])
    assert not [s for s in suggest(task) if s.category is Category.LEARNING]


def test_operator_learning_suggestions_follow_the_data():
    problem, u, nu, bulk, _ = heat_problem()
    varying = {nu: np.ones((4,))}
    pinn = problem.task(unknown=[u], varying=varying)
    (found,) = [s for s in suggest(pinn) if s.category is Category.LEARNING]
    assert found.rule == "PhysicsInformed"
    assert "varying inputs" in found.method

    data = FunctionData(on=bulk, noisy=True)
    supervised = problem.task(unknown={u: data}, varying=varying)
    (found,) = [s for s in suggest(supervised) if s.category is Category.LEARNING]
    assert found.rule == "SupervisedSurrogate"
    assert "operator learning" in found.method
    assert "noisy" in found.why
    assert found.evidence[0].rule == "training_mode"


def test_observed_unknown_without_batch_gets_a_surrogate_and_shows_in_the_report():
    problem, u, _, bulk, _ = heat_problem()
    task = problem.task(unknown={u: FunctionData(on=bulk)})
    (found,) = [s for s in suggest(task) if s.category is Category.LEARNING]
    assert "regression" in found.method
    assert "observed u" in AnalysisContext(task).report()


def test_a_kernel_integral_over_a_copy_of_the_interval_passes_the_pipeline():
    x, y = Variable("x", dim=1), Variable("y", dim=1)
    kernel = FunctionSymbol(Variable("K", dim=1), x * y)
    f = FunctionSymbol(Variable("f", dim=1), y)
    g = FunctionSymbol(Variable("g", dim=1), x)
    constraint = Eq(g, integral(kernel * f, Domain("Iy", ambient=y))).on(
        Domain("I", ambient=x)
    )
    task = Problem((constraint,)).task(unknown=[g], fixed=[kernel, f])
    assert AnalysisContext(task).ok


class TestDataLater:
    """Data given after the task is built, with `set_data`."""

    def setup_method(self):
        self.problem, self.u, self.nu, self.bulk, _ = heat_problem()

    def test_data_can_be_given_later(self):
        task = self.problem.task(unknown=[self.u], varying=[self.nu])
        assert not task.data
        task.set_data(self.nu, FunctionData(np.ones(5), noisy=True))
        assert len(task.data[self.nu].samples) == 5 and task.data[self.nu].noisy
        task.set_data(self.u, FunctionData(on=self.bulk))
        assert task.observed == {self.u: FunctionData(on=self.bulk)}
        assert training_modes(task)[self.u] is TrainingMode.DATA_DRIVEN

    def test_data_given_later_is_checked(self):
        task = self.problem.task(unknown=[self.u], varying=[self.nu])
        with pytest.raises(TaskError, match="one value per instance"):
            task.set_data(self.nu, 0.5)
        with pytest.raises(TaskError, match="not in the problem"):
            task.set_data(FunctionSymbol(Variable("w", dim=1), None), 1.0)

    def test_an_analysis_keeps_the_data_it_was_made_with(self):
        task = self.problem.task(unknown=[self.u])
        ctx = AnalysisContext(task)
        task.set_data(self.u, FunctionData())
        assert training_modes(ctx)[self.u] is TrainingMode.PHYSICS_INFORMED
        assert training_modes(task)[self.u] is TrainingMode.DATA_DRIVEN

    def test_observations_are_per_instance_when_something_varies(self):
        task = self.problem.task(unknown=[self.u], varying=[self.nu])
        assert task.per_instance(self.u) and task.per_instance(self.nu)
        alone = self.problem.task(unknown=[self.u])
        assert not alone.per_instance(self.u)
