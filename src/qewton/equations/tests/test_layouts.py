"""How the samples of a learned mapping are laid out, and what that suggests."""

# pylint: disable=invalid-name  # names mirror the notation: Omega
import numpy as np
import pytest

from qewton.equations import (
    AnalysisContext,
    Discretization,
    Domain,
    Eq,
    FunctionSymbol,
    Problem,
    Samples,
    TaskError,
    Variable,
    domain,
    lap,
    learn,
)
from qewton.equations.analysis.suggestions import rules
from qewton.equations.diagnostics import Severity
from qewton.geometries.base import Structure
from qewton.geometries.discrete.grid_geometry import GridGeometry

from test_markers import unit_square  # pylint: disable=import-error

x, t = Variable("x", dim=2), Variable("t", dim=1)
f = FunctionSymbol(Variable("f", dim=1), x)
u = FunctionSymbol(Variable("u", dim=2), x)  # a vector field
nu = FunctionSymbol(Variable("nu", dim=1), None)  # a parameter
heat = FunctionSymbol(Variable("T", dim=1), x * t)


def context(**arguments):
    return AnalysisContext(learn(**arguments))


def layout(function, **arguments):
    return context(**arguments).sample_layouts[function]


def methods(ctx):
    return {s.rule: s for s in ctx.suggestions}


def messages(ctx, severity):
    return [d.message for d in ctx.diagnostics if d.severity is severity]


def grid(n1, n2):
    axes = np.meshgrid(np.linspace(0, 1, n1), np.linspace(0, 1, n2), indexing="ij")
    return GridGeometry(x, np.stack(axes, -1), name="Box")


class TestReading:
    @pytest.mark.parametrize(
        ("shape", "discretization", "sizes"),
        [
            ((32, 32, 2), Discretization.GRID, {(32, 32)}),
            ((400, 2), Discretization.POINTS, {(400,)}),
            ((2,), Discretization.VALUES, {()}),
        ],
    )
    def test_a_vector_field(self, shape, discretization, sizes):
        found = layout(u, inputs=[f], outputs={u: np.zeros((5, *shape))})
        assert (found.discretization, found.sizes) == (discretization, sizes)
        assert not found.placed and not found.varies

    @pytest.mark.parametrize(
        ("shape", "discretization"),
        [
            ((400,), Discretization.POINTS),
            ((400, 1), Discretization.POINTS),
            ((32, 32), Discretization.GRID),
            ((32, 32, 1), Discretization.GRID),
        ],
    )
    def test_a_scalar_may_keep_an_axis_of_one(self, shape, discretization):
        found = layout(f, inputs={f: np.zeros((5, *shape))}, outputs=[u])
        assert found.discretization is discretization

    def test_one_block_per_coordinate(self):
        # Points in x at 20 times, or a grid in x and t.
        points = layout(heat, inputs=[f], outputs={heat: np.zeros((3, 100, 20))})
        assert points.discretization is Discretization.POINTS
        cube = layout(heat, inputs=[f], outputs={heat: np.zeros((3, 8, 8, 20))})
        assert cube.discretization is Discretization.GRID

    def test_a_parameter_is_one_value_per_sample(self):
        found = layout(nu, inputs={nu: np.random.rand(30)}, outputs=[u])
        assert found.discretization is Discretization.VALUES

    def test_samples_of_different_sizes(self):
        data = [np.zeros((n, 2)) for n in (100, 150, 120)]
        found = layout(u, inputs=[f], outputs={u: data})
        assert found.discretization is Discretization.POINTS and found.varies
        assert found.where() == "100 to 150 points"

    def test_a_function_constant_in_each_sample_is_noted(self):
        ctx = context(inputs={f: np.zeros((5, 1))}, outputs=[u])
        assert ctx.sample_layouts[f].discretization is Discretization.VALUES
        assert any("constant in each" in m for m in messages(ctx, Severity.INFO))

    def test_shapes_that_read_as_nothing_are_errors(self):
        ctx = context(inputs={f: np.zeros((5, 7, 3, 4))}, outputs=[u])
        (message,) = messages(ctx, Severity.ERROR)
        assert "shape (7, 3, 4)" in message and "x: (n_x1, n_x2) or (n_x)" in message
        assert f not in ctx.sample_layouts and not ctx.ok
        assert "Suggestions" not in ctx.report()

    def test_samples_reading_both_as_values_and_as_points_are_errors(self):
        ctx = context(inputs=[f], outputs={u: [np.zeros(2), np.zeros((9, 2))]})
        assert any("read as" in m for m in messages(ctx, Severity.ERROR))


class TestGeometries:
    def test_samples_at_the_nodes_of_a_mesh(self):
        Omega = domain(unit_square(name="Omega"))
        found = layout(u, inputs=[f], outputs={u: np.zeros((5, 4, 2))}, on={u: Omega})
        assert found.placed and found.on == Omega
        assert found.structure is Structure.MESH
        assert found.where() == "the 4 mesh nodes of Omega"

    def test_samples_on_a_grid_geometry(self):
        Box = domain(grid(4, 5))
        found = layout(f, inputs={f: np.zeros((5, 4, 5))}, outputs=[u], on={f: Box})
        assert found.discretization is Discretization.GRID and found.placed

    def test_samples_elsewhere_are_warned_about(self):
        Omega = domain(unit_square(name="Omega"))
        ctx = context(inputs=[f], outputs={u: np.zeros((5, 9, 2))}, on={u: Omega})
        assert not ctx.sample_layouts[u].placed
        assert any(
            "do not sit at the points" in m for m in messages(ctx, Severity.WARNING)
        )

    def test_the_set_of_the_equations_places_the_samples(self):
        Omega = domain(unit_square(name="Omega"))
        T = FunctionSymbol(Variable("T", dim=1), x)
        problem = Problem((Eq(-lap(T, x), f).on(Omega),))
        ctx = AnalysisContext(
            learn(
                inputs={f: np.zeros((5, 4))},
                outputs={T: np.zeros((5, 7))},
                problem=problem,
            )
        )
        assert ctx.sample_layouts[f].on == Omega
        assert not ctx.sample_layouts[T].placed
        # Not given by the user, so only a note.
        assert any("do not sit at the points" in m for m in messages(ctx, Severity.INFO))

    def test_a_set_without_points_places_nothing(self):
        Omega = Domain("Omega", ambient=x)
        found = layout(u, inputs=[f], outputs={u: np.zeros((5, 9, 2))}, on={u: Omega})
        assert not found.placed


class TestLearn:
    def test_all_functions_have_one_number_of_samples(self):
        with pytest.raises(TaskError, match="f: 4, u: 5"):
            learn(inputs={f: np.zeros((4, 3))}, outputs={u: np.zeros((5, 3, 2))})

    def test_inputs_can_be_placed_too(self):
        Omega = domain(unit_square(name="Omega"))
        task = learn(inputs={f: np.zeros((2, 4))}, outputs=[u], on={f: Omega})
        assert task.mapping.on == {f: Omega} and u not in task.mapping.on

    def test_a_set_outside_the_inputs_is_refused(self):
        with pytest.raises(TaskError, match="not among the function's inputs"):
            learn(inputs=[nu], outputs=[u], on={nu: Domain("Omega", ambient=x)})

    def test_samples_are_read_once(self):
        data = np.zeros((3, 4))
        task = learn(inputs={f: data}, outputs=[u])
        assert isinstance(task.mapping.samples[f], Samples)
        assert task.mapping.samples[f].source is data
        assert task.mapping.count == 3

    def test_the_report_shows_the_data(self):
        ctx = context(
            inputs={f: np.zeros((3, 8, 8))}, outputs={u: np.zeros((3, 8, 8, 2))}
        )
        report = ctx.report()
        assert "Data\n  f: 3 samples, a 8 × 8 grid" in report


class TestSuggestions:
    def test_fields_on_a_grid(self):
        found = methods(
            context(
                inputs={f: np.zeros((500, 64, 64))},
                outputs={u: np.zeros((500, 64, 64, 2))},
            )
        )
        assert "a 64 × 64 grid" in found["FourierNeuralOperator"].why
        assert "the same in every sample" in found["PodRegression"].why
        assert {"FewSamples", "GraphOperator", "SupervisedSurrogate"}.isdisjoint(found)

    def test_grids_of_several_resolutions(self):
        data = [np.zeros((n, n)) for n in (32, 64)] * 100
        found = methods(
            context(
                inputs={f: data}, outputs={u: [np.zeros((*d.shape, 2)) for d in data]}
            )
        )
        assert "across resolutions" in found["FourierNeuralOperator"].why
        assert "PodRegression" not in found and "GraphOperator" in found

    def test_a_parameter_to_a_field_on_a_mesh(self):
        Omega = domain(unit_square(name="Omega"))
        found = methods(
            context(
                inputs={nu: np.random.rand(40)},
                outputs={u: np.zeros((40, 4, 2))},
                on={u: Omega},
            )
        )
        assert "mesh nodes of Omega" in found["GraphOperator"].why
        assert "coordinates" not in found["DeepOperatorNetwork"].why
        assert "only 40 samples" in found["FewSamples"].why
        assert "FourierNeuralOperator" not in found

    def test_points_without_positions(self):
        found = methods(
            context(inputs={nu: np.random.rand(200)}, outputs={u: np.zeros((200, 50, 2))})
        )
        assert "if the same in every sample" in found["PodRegression"].why
        assert "learn(on=...)" in found["DeepOperatorNetwork"].why

    def test_values_to_values(self):
        q = FunctionSymbol(Variable("q", dim=1), None)
        found = methods(
            context(inputs={nu: np.random.rand(200)}, outputs={q: np.random.rand(200)})
        )
        assert set(found) == {"ValueRegression"}

    def test_a_field_to_values(self):
        q = FunctionSymbol(Variable("q", dim=1), None)
        found = methods(
            context(inputs={f: np.zeros((200, 16, 16))}, outputs={q: np.zeros(200)})
        )
        assert set(found) == {"FieldEncoder"}
        assert "from f: a 16 × 16 grid" in found["FieldEncoder"].why

    def test_data_read_on_access_is_streamed(self, tmp_path):
        np.save(tmp_path / "u.npy", np.zeros((200, 8, 8, 2)))
        stored = np.load(tmp_path / "u.npy", mmap_mode="r")
        found = methods(context(inputs={f: stored[..., 0]}, outputs={u: stored}))
        assert found["StreamedTraining"].why == "f, u: read on access"

    def test_large_data_is_streamed(self, monkeypatch):
        monkeypatch.setattr(rules, "LARGE_DATA", 1000)
        found = methods(
            context(
                inputs={f: np.zeros((200, 8, 8))}, outputs={u: np.zeros((200, 8, 8, 2))}
            )
        )
        assert "GB of samples" in found["StreamedTraining"].why

    def test_without_samples_the_general_method_remains(self):
        found = methods(context(inputs=[f], outputs=[u]))
        assert "supervised operator learning" in found["SupervisedSurrogate"].method
        assert "PodRegression" not in found
