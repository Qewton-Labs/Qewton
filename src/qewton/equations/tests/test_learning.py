"""Learning a mapping from data, with or without equations: `learn`."""

# pylint: disable=invalid-name  # names mirror the notation: Omega
import numpy as np
import pytest

from qewton.equations import (
    AnalysisContext,
    Boundary,
    Domain,
    Eq,
    FunctionSymbol,
    Problem,
    Role,
    TaskError,
    Variable,
    lap,
    learn,
)
from qewton.equations.analysis.structure.batching import BatchMode
from qewton.equations.analysis.training import TrainingMode

x = Variable("x", dim=2)
Omega = Domain("Omega", ambient=x)
f, g, u = (FunctionSymbol(Variable(name, dim=1), x) for name in "fgu")


def report_sections(ctx):
    return [line for line in ctx.report().splitlines() if not line.startswith(" ")]


class TestTask:
    def test_inputs_vary_and_outputs_are_observed_unknowns(self):
        task = learn(inputs=[f, g], outputs=[u])
        assert task.roles == {f: Role.VARYING, g: Role.VARYING, u: Role.UNKNOWN}
        assert task.unknowns == (u,)
        assert task.observed[u].on is None
        assert (task.mapping.inputs, task.mapping.outputs) == ((f, g), (u,))
        assert str(task.mapping) == "u from f, g"

    def test_all_inputs_share_one_sample_axis(self):
        # The i-th sample is the i-th entry of every input: one batch axis.
        task = learn(inputs=[f, g], outputs=[u])
        (axis,) = set(task.batch_axes.values())
        assert axis.name == "sample" and set(task.batch_axes) == {f, g}

    def test_the_sample_axis_avoids_the_names_of_coordinates(self):
        sample = Variable("sample", dim=1)
        h = FunctionSymbol(Variable("h", dim=1), sample)
        task = learn(inputs=[h], outputs=[u])
        assert task.batch_axes[h].name == "sample_"

    def test_samples_are_read_as_samples(self):
        inputs = np.zeros((10, 50, 1))
        outputs = np.ones((10, 50, 1))
        task = learn(inputs={f: inputs, g: None}, outputs={u: outputs})
        assert set(task.data) == {f, u}
        assert task.data[u].samples.source is outputs and task.sample_count == 10
        assert "observed u: 10 samples of shape (50, 1)" in str(task)

    def test_outputs_sampled_on_part_of_where_they_live(self):
        task = learn(inputs=[f], outputs=[u], on={u: Boundary(Omega)}, noisy=True)
        assert task.observed[u].on == Boundary(Omega)
        assert task.observed[u].noisy

    @pytest.mark.parametrize(
        ("arguments", "error", "message"),
        [
            (
                {"inputs": [f, u], "outputs": [u]},
                TaskError,
                "both an input and an output",
            ),
            ({"inputs": [f], "outputs": []}, ValueError, "at least one output"),
            ({"inputs": ["f"], "outputs": [u]}, TypeError, "functions as keys"),
            ({"inputs": "f", "outputs": [u]}, TypeError, "must be a list or a dict"),
            (
                {"inputs": [f], "outputs": [u], "on": {g: Omega}},
                TaskError,
                "inputs and outputs only",
            ),
            (
                {"inputs": [f], "outputs": [u], "on": {f: "Omega"}},
                TypeError,
                "must be a set",
            ),
        ],
    )
    def test_mistakes_are_refused(self, arguments, error, message):
        with pytest.raises(error, match=message):
            learn(**arguments)


class TestProblemWithoutEquations:
    def test_the_functions_are_the_problem(self):
        task = learn(inputs=[f, g], outputs=[u])
        assert not task.problem.constraints
        assert task.problem.functions == (f, g, u)
        assert task.problem.symbols() == {f, g, u}
        assert task.problem.coordinates() == {x}
        assert "functions without equations: f, g, u" in str(task.problem)

    def test_a_problem_needs_a_constraint_or_a_function(self):
        with pytest.raises(ValueError, match="constraint or function"):
            Problem(())


class TestAnalysisOfData:
    def test_the_outputs_depend_on_the_inputs(self):
        ctx = AnalysisContext(learn(inputs=[f, g], outputs=[u]))
        (axis,) = set(ctx.task.batch_axes.values())
        assert ctx.inherited_batch_axes == {u: (axis,)}
        modes = {e.owner: (e.mode, e.reaches) for e in ctx.batching.entries}
        assert modes == {
            f: (BatchMode.MAPPING, (u,)),
            g: (BatchMode.MAPPING, (u,)),
        }

    def test_data_everywhere_is_data_driven(self):
        ctx = AnalysisContext(learn(inputs=[f, g], outputs=[u]))
        assert ctx.training_modes == {u: TrainingMode.DATA_DRIVEN}
        methods = [s.method for s in ctx.suggestions]
        assert any("supervised operator learning" in m for m in methods)
        assert ctx.ok and not ctx.diagnostics

    def test_the_report_has_no_equation_sections(self):
        ctx = AnalysisContext(learn(inputs=[f, g], outputs=[u]))
        sections = report_sections(ctx)
        assert "Equations" in sections and "Suggestions" in sections
        assert "Normalized" not in sections and "Classification" not in sections
        assert "learns u from f, g" in ctx.report()


class TestWithKnownPhysics:
    """-Δu = f is known; g only enters through the data."""

    problem = Problem((Eq(-lap(u, x), f).on(Omega),))

    def test_functions_outside_the_equations_join_the_problem(self):
        task = learn(inputs=[f, g], outputs=[u], problem=self.problem)
        assert task.problem.constraints == self.problem.constraints
        assert task.problem.functions == (g,)

    def test_equations_and_data_are_both_analysed(self):
        ctx = AnalysisContext(learn(inputs=[f, g], outputs=[u], problem=self.problem))
        modes = {e.owner: e.mode for e in ctx.batching.entries}
        assert modes == {f: BatchMode.SOURCE_ONLY, g: BatchMode.MAPPING}
        assert ctx.classification.pde_types
        sections = report_sections(ctx)
        assert "Normalized" in sections and "Classification" in sections


class TestData:
    """Data of a learning task: FunctionData, fixed values and data given later."""

    problem = Problem((Eq(-lap(u, x), f).on(Omega),))

    def test_inputs_can_be_noisy_too(self):
        from qewton.equations import (
            FunctionData,
        )  # pylint: disable=import-outside-toplevel

        task = learn(inputs={f: FunctionData(np.zeros((4, 3)), noisy=True)}, outputs=[u])
        assert task.data[f].noisy and not task.data[u].noisy

    def test_other_functions_get_values_through_fixed(self):
        k = FunctionSymbol(Variable("k", dim=1), None)
        problem = Problem((Eq(-k * lap(u, x), f).on(Omega),))
        task = learn(inputs=[f], outputs=[u], problem=problem, fixed={k: 2.0})
        assert str(task.data[k]) == "a value"
        assert not task.diagnostics  # every fixed function has a value

    def test_samples_given_later_share_the_count(self):
        task = learn(inputs=[f], outputs={u: np.zeros((5, 3))})
        task.set_data(f, np.ones((5, 3)))
        assert task.sample_count == 5
        with pytest.raises(TaskError, match="f has 4"):
            task.set_data(f, np.ones((4, 3)))
