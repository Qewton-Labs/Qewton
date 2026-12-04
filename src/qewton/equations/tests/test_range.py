import numpy as np
import pytest

from qewton.equations import AnalysisContext, Range, Role, TaskError
from qewton.equations.fixtures import advection, poisson


def symbol(problem, name):
    return next(s for s in problem.symbols() if s.variable.name == name)


def test_a_varying_constant_can_have_a_range():
    p = poisson()
    nu = symbol(p, "nu")
    task = p.task(unknown=[symbol(p, "u")], varying={nu: Range(0.01, 0.1, scale="log")})
    assert task.roles[nu] is Role.VARYING
    assert task.batch_axes[nu].name == "p_nu"
    assert task.data[nu].value == Range(0.01, 0.1, "log")


def test_a_range_is_one_number_per_instance_also_for_a_function_of_space():
    # as an array of single values: the function is constant on each instance
    p = poisson()
    p.task(unknown=[symbol(p, "u")], varying={symbol(p, "g"): Range(0, 1)})


def test_a_range_needs_a_varying_function():
    p = poisson()
    with pytest.raises(TaskError, match="must be varying, not fixed"):
        p.task(unknown=[symbol(p, "u")], fixed={symbol(p, "nu"): Range(0, 1)})


def test_a_range_needs_a_scalar_function():
    p = advection()
    with pytest.raises(TaskError, match=r"a has shape \(2,\)"):
        p.task(unknown=[symbol(p, "u")], varying={symbol(p, "a"): Range(0, 1)})


def test_the_analysis_treats_a_range_like_any_varying_value():
    p = poisson()
    nu = symbol(p, "nu")
    ctx = AnalysisContext(p.task(unknown=[symbol(p, "u")], varying={nu: Range(1, 2)}))
    assert ctx.ok
    (entry,) = ctx.batching.entries
    assert entry.mode.value == "operator, affine"


def test_the_task_prints_its_ranges():
    p = poisson()
    task = p.task(
        unknown=[symbol(p, "u")],
        varying={symbol(p, "nu"): Range(0.01, 0.1, "log"), symbol(p, "f"): Range(-1, 1)},
    )
    assert "data of f: range [-1, 1]" in str(task)
    assert "data of nu: range [0.01, 0.1] (log)" in str(task)


@pytest.mark.parametrize(
    ("args", "error", "match"),
    [
        ((1, 1), ValueError, "low < high"),
        ((2, 1), ValueError, "low < high"),
        ((0, float("inf")), ValueError, "finite"),
        ((0, 1, "cubic"), ValueError, "one of 'linear', 'log'"),
        ((0, 1, "log"), ValueError, "low > 0"),
        ((True, 2), TypeError, "numbers"),
        (("0", 1), TypeError, "numbers"),
    ],
)
def test_range_validates_its_arguments(args, error, match):
    with pytest.raises(error, match=match):
        Range(*args)


@pytest.mark.parametrize("scale", ["linear", "log"])
def test_samples_lie_in_the_range_and_repeat_with_a_seed(scale):
    r = Range(0.01, 10, scale)
    values = r.sample(1000, seed=3)
    assert values.shape == (1000,)
    assert values.min() >= 0.01 and values.max() <= 10
    assert np.array_equal(values, r.sample(1000, seed=3))


def test_log_samples_spread_over_the_orders_of_magnitude():
    # evenly in the exponent: about a third of the values in each decade
    values = Range(0.01, 10, "log").sample(3000, seed=0)
    below_tenth = np.mean(values < 0.1)
    assert 0.28 < below_tenth < 0.38
    assert np.mean(Range(0.01, 10).sample(3000, seed=0) < 0.1) < 0.02
