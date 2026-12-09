"""Batch axes of data: shared by BatchAxes objects, products, and their checks."""

# pylint: disable=invalid-name  # names mirror the notation: Omega
import numpy as np
import pytest

from qewton.backends import NumPyBackend
from qewton.config import BatchAxes, DataConfiguration, GeometryAxes
from qewton.equations import (
    AnalysisContext,
    Eq,
    FunctionData,
    FunctionSymbol,
    Problem,
    Range,
    Samples,
    TaskError,
    TaskKind,
    Variable,
    div,
    domain,
    grad,
    learn,
)
from qewton.equations.diagnostics import Severity
from qewton.equations.model import Instances
from qewton.geometries.discrete.point_cloud import PointCloud

x = Variable("x", dim=2)
cloud = PointCloud(x, np.random.default_rng(0).random((20, 2)))
Omega = domain(cloud, name="Omega")
u = FunctionSymbol(Variable("u", dim=1), x)
a = FunctionSymbol(Variable("a", dim=1), x)
f = FunctionSymbol(Variable("f", dim=1), x)
nu = FunctionSymbol(Variable("nu", dim=1), None)
diffusion = Problem((Eq(-div(a * grad(u, x), x) + nu * u, f).on(Omega),))


def on_cloud(data, *batch):
    """`data` whose axes are `batch`, then the points of the cloud."""
    return FunctionData(data, config=DataConfiguration(*batch, GeometryAxes(cloud)))


def fields(count, seed=0):
    return np.random.default_rng(seed).random((count, 20))


def errors(task):
    ctx = AnalysisContext(task)
    return [d.message for d in ctx.diagnostics if d.severity is Severity.ERROR]


def names(task):
    return {key.name: str(axis.name) for key, axis in task.batch_axes.items()}


class TestTaskKinds:
    def test_samples_per_instance_make_a_learned_mapping(self):
        task = diffusion.task(varying={f: fields(4)}, unknown={u: fields(4, seed=1)})
        assert task.observed_per_instance == (u,)
        assert task.kind is TaskKind.LEARNED_MAPPING

    def test_one_observation_while_inputs_vary_is_an_inverse_problem(self):
        task = diffusion.task(
            varying={nu: np.ones(5)}, unknown={u: on_cloud(np.zeros(20))}
        )
        assert task.observed_per_instance == ()
        assert task.kind is TaskKind.INVERSE

    def test_observations_of_one_instance_are_an_inverse_problem(self):
        task = diffusion.task(unknown={u: on_cloud(np.zeros(20))})
        assert task.kind is TaskKind.INVERSE


class TestSharedAxes:
    def test_one_axis_per_varying_function_by_default(self):
        task = diffusion.task(varying={a: fields(4), f: fields(3)}, unknown=[u])
        assert names(task) == {"a": "p_a", "f": "p_f"}

    def test_the_same_batch_axes_object_is_one_axis(self):
        B = BatchAxes(None)
        task = diffusion.task(
            varying={a: on_cloud(fields(4), B), f: on_cloud(fields(4), B)},
            unknown=[u],
        )
        assert names(task) == {"a": "p_a_f", "f": "p_a_f"}

    def test_learn_pairs_its_inputs_unless_their_objects_differ(self):
        paired = learn(inputs={a: fields(4), f: fields(4)}, outputs=[u])
        assert names(paired) == {"a": "sample", "f": "sample"}
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        crossed = learn(
            inputs={a: on_cloud(fields(4), Ba), f: on_cloud(fields(3), Bf)},
            outputs={u: on_cloud(np.zeros((4, 3, 20)), Ba, Bf)},
        )
        assert names(crossed) == {"a": "p_a", "f": "p_f"}
        assert crossed.sample_count == 12

    def test_a_varying_function_keeps_its_axis_when_its_data_changes(self):
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        task = diffusion.task(
            varying={a: on_cloud(fields(4), Ba), f: on_cloud(fields(3), Bf)},
            unknown=[u],
        )
        with pytest.raises(TaskError, match="start with the same BatchAxes"):
            task.set_data(f, on_cloud(fields(4), Ba))
        task.set_data(f, on_cloud(fields(3), BatchAxes(None)))


class TestProducts:
    def test_observations_of_every_combination(self):
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        task = diffusion.task(
            varying={a: on_cloud(fields(4), Ba), f: on_cloud(fields(3), Bf)},
            unknown={u: on_cloud(np.zeros((3, 4, 20)), Bf, Ba)},
        )
        layout = AnalysisContext(task).sample_layouts[u]
        assert not errors(task)
        assert layout.batch_shape == (3, 4) and layout.count == 12
        assert [str(axis.name) for axis in layout.batch] == ["p_f", "p_a"]
        assert str(layout).startswith("u: 12 samples (3 × 4 over p_f, p_a)")

    def test_an_instance_is_an_index_per_axis(self):
        data = np.arange(3 * 4 * 20, dtype=float).reshape(3, 4, 20)
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        task = diffusion.task(
            varying={a: on_cloud(fields(4), Ba), f: on_cloud(fields(3), Bf)},
            unknown={u: on_cloud(data, Bf, Ba)},
        )
        layout = AnalysisContext(task).sample_layouts[u]
        assert np.array_equal(layout.tensor((2, 1), NumPyBackend), data[2, 1][..., None])

    def test_a_fresh_batch_axes_is_the_one_axis_left(self):
        task = diffusion.task(
            varying={a: fields(4)},
            unknown={u: on_cloud(np.zeros((4, 20)), BatchAxes(None))},
        )
        assert not errors(task)
        layout = AnalysisContext(task).sample_layouts[u]
        assert [str(axis.name) for axis in layout.batch] == ["p_a"]

    def test_data_may_declare_a_dependence_the_equations_do_not_tell(self):
        problem = Problem((), functions=(u, nu))
        Bnu = BatchAxes(None)
        task = problem.task(
            varying={nu: FunctionData(np.ones(5), config=DataConfiguration(Bnu))},
            unknown={u: on_cloud(np.zeros((5, 20)), Bnu)},
        )
        assert not errors(task)
        assert AnalysisContext(task).sample_layouts[u].batch == (task.batch_axes[nu],)

    def test_one_observation_of_an_unknown_that_does_not_vary(self):
        problem = Problem((), functions=(u, nu))
        task = problem.task(varying={nu: np.ones(5)}, unknown={u: on_cloud(np.zeros(20))})
        layout = AnalysisContext(task).sample_layouts[u]
        assert layout.batch == () and layout.count == 1


class TestChecks:
    def test_several_axes_need_a_configuration(self):
        task = diffusion.task(
            varying={a: fields(4), f: fields(3)}, unknown={u: np.zeros((4, 3, 20))}
        )
        assert any("depends on 2 batch axes (p_a, p_f)" in m for m in errors(task))

    def test_an_axis_the_unknown_depends_on_is_missing(self):
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        task = diffusion.task(
            varying={a: on_cloud(fields(4), Ba), f: on_cloud(fields(3), Bf)},
            unknown={u: on_cloud(np.zeros((4, 20)), Ba)},
        )
        assert any("depends on f (batch axis p_f)" in m for m in errors(task))

    def test_numbers_of_instances_along_an_axis_agree(self):
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        with pytest.raises(TaskError, match="along p_a pair up.*a has 4, others u: 5"):
            diffusion.task(
                varying={a: on_cloud(fields(4), Ba), f: on_cloud(fields(3), Bf)},
                unknown={u: on_cloud(np.zeros((3, 5, 20)), Bf, Ba)},
            )

    def test_observations_need_the_values_of_what_they_depend_on(self):
        task = diffusion.task(
            varying={a: fields(4), nu: Range(0.1, 1.0)}, unknown={u: np.zeros((4, 20))}
        )
        assert any(
            "depend on nu (batch axis p_nu), whose values" in m for m in errors(task)
        )

    def test_batch_axes_that_cannot_be_told(self):
        task = diffusion.task(
            varying={a: fields(4), f: fields(3)},
            unknown={u: on_cloud(np.zeros((4, 3, 20)), BatchAxes(None), BatchAxes(None))},
        )
        assert any(
            "2 BatchAxes of the data of u are no varying" in m for m in errors(task)
        )

    def test_two_batch_axes_for_one_axis(self):
        Ba = BatchAxes(None)
        with pytest.raises(TaskError, match="Two BatchAxes of the data of u stand for"):
            diffusion.task(
                varying={a: on_cloud(fields(4), Ba)},
                unknown={u: on_cloud(np.zeros((4, 4, 20)), Ba, Ba)},
            )

    def test_a_varying_function_has_one_batch_axes(self):
        with pytest.raises(TaskError, match="one batch axis, its own"):
            diffusion.task(
                varying={
                    a: on_cloud(np.zeros((4, 3, 20)), BatchAxes(None), BatchAxes(None))
                }
            )


class TestInstances:
    def test_numbering_is_row_major(self):
        instances = Instances((a.variable, f.variable), (4, 3))
        assert len(instances) == 12 and instances.index(5) == (1, 2)
        assert instances.project((1, 2), (f.variable,)) == (2,)

    def test_one_axis_draws_as_the_samples_do(self):
        instances = Instances((a.variable,), (50,))
        drawn = instances.draw(10, seed=3)
        assert tuple(i for (i,) in drawn) == Samples.of(np.zeros((50, 2))).indices(10, 3)
        assert len(Instances((), ()).draw(5)) == 1

    def test_the_batch_shape_of_samples(self):
        samples = Samples.of(np.zeros((3, 4, 20)))
        assert samples.batch_shape(2) == (3, 4) and samples.batch_shape(0) == ()
        ragged = Samples.of([np.zeros((4, 20)), np.zeros((5, 20))])
        with pytest.raises(ValueError, match="different batch lengths"):
            ragged.batch_shape(2)


class TestSides:
    def test_inputs_and_outputs_pair_up_over_the_axes_of_the_outputs(self):
        Ba, Bf = BatchAxes(None), BatchAxes(None)
        task = diffusion.task(
            varying={a: on_cloud(fields(4), Ba), f: on_cloud(fields(3), Bf)},
            unknown={u: on_cloud(np.zeros((3, 4, 20)), Bf, Ba)},
        )
        sides = AnalysisContext(task).sample_layouts.sides(task)
        assert sides.unpaired is None
        instances = sides.instances
        assert [str(axis.name) for axis in instances.axes] == ["p_a", "p_f"]
        assert len(instances) == 12

    def test_a_task_without_observations_does_not_pair_up(self):
        task = diffusion.task(varying={a: fields(4)}, unknown=[u])
        sides = AnalysisContext(task).sample_layouts.sides(task)
        assert sides.unpaired == "the task has no sampled outputs"
        assert sides.instances is None
