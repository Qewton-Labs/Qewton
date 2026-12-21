"""Sources of samples, layouts of array data and the kinds of data."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, I
import numpy as np
import pytest

from qewton.config.axes import BatchAxes, EllipsisAxes, FeatureAxes, GeometryAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.variables import TimeVariable, Variable
from qewton.geometries import GridGeometry, Interval
from qewton.problems.equations import (
    ArrayData,
    Coord,
    Data,
    DomainData,
    ExpressionData,
    FileSamples,
    FunctionSymbol,
    Instances,
    LazySamples,
    Layout,
    ListSamples,
    Samples,
    Slice,
    StackedSamples,
    domain,
    sin,
)
from .meshes import unit_square

x = Variable("x", dim=2)
y = Variable("y", dim=2)
t = TimeVariable()
mesh = unit_square(x, name="Omega")
times = GridGeometry(t, np.linspace(0.0, 1.0, 10)[:, None], name="I")
Omega, I = domain(mesh), domain(times)

u = FunctionSymbol(Variable("u", dim=1), x * t)
f = FunctionSymbol(Variable("f", dim=1), x)
v = FunctionSymbol(Variable("v", dim=2), x)
A = FunctionSymbol(Variable("A", dim=(2, 2)), x)
w = FunctionSymbol(Variable("w", dim=1), x * y)
nu = FunctionSymbol(Variable("nu", dim=1), None)


class Sequence:
    """A sequence giving one array per index, read on access."""

    def __init__(self, count: int, shape: tuple[int, ...]):
        self.count, self.shape_of_sample, self.read = count, shape, []

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> np.ndarray:
        self.read.append(index)
        return np.zeros(self.shape_of_sample)


class Pairs(Sequence):
    """A sequence giving pairs of arrays, as a dataset of inputs and outputs."""

    def __getitem__(self, index: int) -> tuple:
        return np.zeros(self.shape_of_sample), np.zeros(self.shape_of_sample)


def layout(function, values, **options) -> Layout:
    """The layout of array data for `function`, in a task of its own."""
    return ArrayData(values, **options).check(function, Instances())


class TestSamples:
    def test_an_array_is_one_stack_of_samples(self):
        samples = Samples.of(np.zeros((5, 4, 1)))
        assert isinstance(samples, StackedSamples)
        assert samples.shapes == {(5, 4, 1)} and not samples.per_sample
        assert str(samples) == "an array of shape (5, 4, 1)"

    def test_numbers_in_nested_lists_are_one_array(self):
        samples = Samples.of([[0.0], [1.0], [2.0]])
        assert isinstance(samples, StackedSamples) and samples.shapes == {(3, 1)}

    def test_a_list_of_arrays_holds_one_sample_each(self):
        samples = Samples.of([np.zeros((4, 1)), np.zeros((6, 1))])
        assert isinstance(samples, ListSamples) and samples.per_sample
        assert samples.shapes == {(2, 4, 1), (2, 6, 1)}
        assert str(samples) == "2 arrays of 2 shapes"

    def test_a_sequence_is_probed_for_its_shapes(self):
        long, short = Sequence(100, (4, 1)), Sequence(3, (4, 1))
        samples = Samples.of(long)
        assert isinstance(samples, LazySamples)
        assert samples.shapes == {(100, 4, 1)} and not samples.complete
        assert len(set(long.read)) == 16 and {0, 99} <= set(long.read)
        assert Samples.of(short).complete

    def test_files_are_loaded_on_access(self, tmp_path):
        paths = [tmp_path / f"{i}.npy" for i in range(3)]
        for path in paths:
            np.save(path, np.zeros((4, 1)))
        samples = Samples.from_files(paths, np.load)
        assert isinstance(samples, FileSamples)
        assert samples.shapes == {(3, 4, 1)}
        assert str(samples) == "3 files of shape (4, 1)"

    @pytest.mark.parametrize(
        "values, error, message",
        [
            (0.1, ValueError, "ExpressionData"),
            (np.float64(0.1), ValueError, "ExpressionData"),
            (sin(Coord(x, 0)), ValueError, "ExpressionData"),
            ("data.npy", TypeError, "from_files"),
            ({"u": np.zeros(3)}, TypeError, "dict"),
            ([], ValueError, "No samples"),
            (["a", "b"], TypeError, "arrays, or numbers"),
            (object(), TypeError, "Cannot read samples"),
        ],
    )
    def test_values_that_are_no_samples_are_refused(self, values, error, message):
        with pytest.raises(error, match=message):
            Samples.of(values)

    def test_a_sequence_gives_arrays(self):
        with pytest.raises(TypeError, match="Sample 0 is a tuple"):
            _ = Samples.of(Pairs(3, (2,))).shapes
        with pytest.raises(ValueError, match="No samples"):
            Samples.from_files([], np.load)


class TestLayout:
    def test_positions_follow_the_order_of_the_inputs(self):
        B = BatchAxes(None)
        found = layout(u, np.zeros((5, 4, 10, 1)), batch=B, on=Omega * I)
        assert str(found) == "[batch: 5, x: 4, t: 10, components: 1]"
        assert not found.order_assumed

    def test_open_positions_in_input_order_are_an_assumption(self):
        found = layout(u, np.zeros((5, 7, 11, 1)), batch=BatchAxes(None))
        assert found.order_assumed
        assert str(found).endswith("(order of the inputs assumed)")

    def test_sizes_that_fit_another_order_ask_for_a_configuration(self):
        with pytest.raises(ValueError, match="It fits the order t, x; give a Data"):
            layout(u, np.zeros((5, 10, 4, 1)), batch=BatchAxes(None), on=Omega * I)

    @pytest.mark.parametrize(
        "shape, text",
        [
            ((100, 1), "[x: 100, components: 1]"),
            ((10, 12, 1), "[x: 10×12, components: 1]"),
        ],
    )
    def test_a_coordinate_is_a_list_of_points_or_a_grid(self, shape, text):
        assert str(layout(f, np.zeros(shape))) == text

    def test_coordinates_without_geometries_may_be_scattered_points(self):
        found = layout(u, np.zeros((50, 1)))
        assert str(found) == "[(x, t): 50, components: 1]"

    def test_several_readings_ask_for_a_configuration(self):
        with pytest.raises(ValueError, match="can be read as .* or as"):
            layout(w, np.zeros((5, 6, 7, 1)))

    def test_a_scalar_keeps_an_axis_for_its_component(self):
        with pytest.raises(ValueError, match=r"values\[\.\.\., None\]"):
            layout(f, np.zeros((5, 4)), batch=BatchAxes(None), on=Omega)

    def test_vectors_and_matrices_have_axes_for_their_components(self):
        assert str(layout(v, np.zeros((4, 2)), on=Omega)) == "[x: 4, components: 2]"
        assert str(layout(A, np.zeros((4, 2, 2)), on=Omega)) == "[x: 4, components: 2×2]"
        with pytest.raises(ValueError, match="does not fit"):
            layout(v, np.zeros((4, 3)), on=Omega)

    def test_a_coordinate_fixed_by_the_set_has_no_axes(self):
        found = layout(u, np.zeros((4, 1)), on=Omega * Slice(t, 0))
        assert str(found) == "[x: 4, components: 1]"

    def test_the_set_lives_in_inputs_of_the_function(self):
        with pytest.raises(ValueError, match="lives in t; f does not depend on it"):
            layout(f, np.zeros((4, 10, 1)), on=Omega * I)

    def test_sizes_may_differ_between_samples_where_none_is_known(self):
        samples = [np.zeros((4, 1)), np.zeros((6, 1))]
        found = layout(f, samples, batch=BatchAxes(None))
        assert str(found) == "[batch: 2, x: ?, components: 1]"
        with pytest.raises(ValueError, match="fits none of|does not fit"):
            layout(f, samples, batch=BatchAxes(None), on=Omega)

    def test_a_configuration_names_its_axes_in_stored_order(self):
        B = BatchAxes(None)
        config = DataConfiguration(
            B, GeometryAxes(times), GeometryAxes(mesh), FeatureAxes(u.variable)
        )
        found = layout(u, np.zeros((5, 10, 4, 1)), config=config, on=Omega * I)
        assert str(found) == "[batch: 5, t: 10, x: 4, components: 1]"
        assert not found.order_assumed

    def test_a_configured_geometry_without_coordinate_holds_the_only_one(self):
        config = DataConfiguration(GeometryAxes(shape=(7,)), FeatureAxes(f.variable))
        assert str(layout(f, np.zeros((7, 1)), config=config)) == "[x: 7, components: 1]"
        two = DataConfiguration(
            GeometryAxes(shape=(7,)), GeometryAxes(shape=(3,)), FeatureAxes(u.variable)
        )
        with pytest.raises(ValueError, match="needs the geometry of its coordinate"):
            layout(u, np.zeros((7, 3, 1)), config=two)

    def test_a_configured_continuous_geometry_leaves_its_sizes_open(self):
        config = DataConfiguration(
            GeometryAxes(Interval(t, 0.0, 1.0)),
            GeometryAxes(mesh),
            FeatureAxes(u.variable),
        )
        found = layout(u, np.zeros((8, 4, 1)), config=config, on=Omega)
        assert str(found) == "[t: 8, x: 4, components: 1]"

    @pytest.mark.parametrize(
        "axes, message",
        [
            ((GeometryAxes(mesh),), "has no FeatureAxes"),
            ((GeometryAxes(mesh), FeatureAxes(nu.variable)), "do not fit its output"),
            (
                (GeometryAxes(mesh), GeometryAxes(mesh), FeatureAxes(f.variable)),
                "more than once",
            ),
            ((GeometryAxes(times), FeatureAxes(f.variable)), "GeometryAxes of t"),
            ((EllipsisAxes(), FeatureAxes(f.variable)), "EllipsisAxes"),
        ],
    )
    def test_a_configuration_names_every_axis_of_the_function(self, axes, message):
        with pytest.raises((ValueError, TypeError), match=message):
            layout(f, np.zeros((4, 1)), config=DataConfiguration(*axes))

    def test_a_configured_geometry_agrees_with_the_set(self):
        grid = GridGeometry(x, np.zeros((3, 3, 2)), name="Grid")
        config = DataConfiguration(GeometryAxes(grid), FeatureAxes(f.variable))
        with pytest.raises(ValueError, match=r"Grid \(3×3\), but Omega has the points"):
            layout(f, np.zeros((3, 3, 1)), config=config, on=Omega)

    def test_the_given_axes_stay_unchanged(self):
        B = BatchAxes(None)
        config = DataConfiguration(B, GeometryAxes(mesh), FeatureAxes(f.variable))
        declared = [dim.size for axes in config.axes for dim in axes.shape]
        layout(f, np.zeros((5, 4, 1)), config=config, on=Omega)
        assert B.shape[0].size is None
        assert [dim.size for axes in config.axes for dim in axes.shape] == declared


class TestData:
    @pytest.mark.parametrize(
        "value, kind",
        [
            (np.zeros((4, 1)), ArrayData),
            (0.1, ExpressionData),
            ([0.0, -9.81], ExpressionData),
            (sin(Coord(x, 0)), ExpressionData),
        ],
    )
    def test_a_plain_value_is_read_as_its_kind(self, value, kind):
        assert isinstance(Data.of(value), kind)

    def test_data_is_kept_and_other_values_are_refused(self):
        data = ExpressionData(0.1)
        assert Data.of(data) is data
        with pytest.raises(TypeError, match="give ArrayData, ExpressionData"):
            Data.of(Interval(nu.variable, 0.1, 1.0))

    def test_batch_axes_are_given_once_with_a_dim(self):
        B = BatchAxes(None)
        assert ArrayData(np.zeros((5, 1)), batch=B).batch == (B,)
        with pytest.raises(ValueError, match="needs a dim"):
            ArrayData(np.zeros((5, 1)), batch=BatchAxes())
        with pytest.raises(ValueError, match="given twice"):
            ArrayData(np.zeros((5, 5, 1)), batch=(B, B))
        with pytest.raises(TypeError, match="Expected BatchAxes"):
            ArrayData(np.zeros((5, 1)), batch="B")

    def test_a_configuration_holds_the_batch_axes(self):
        B = BatchAxes(None)
        config = DataConfiguration(B, FeatureAxes(nu.variable))
        assert ArrayData(np.zeros((5, 1)), config=config).batch == (B,)
        with pytest.raises(ValueError, match="in the configuration only"):
            ArrayData(np.zeros((5, 1)), batch=B, config=config)

    def test_samples_one_per_entry_start_with_a_batch_axis(self):
        with pytest.raises(ValueError, match="first axis is a batch axis"):
            ArrayData([np.zeros((4, 1))] * 3)
        config = DataConfiguration(
            GeometryAxes(mesh), BatchAxes(None), FeatureAxes(f.variable)
        )
        with pytest.raises(ValueError, match="first axis is a batch axis"):
            ArrayData([np.zeros((4, 1))] * 3, config=config)

    def test_array_data_lies_on_a_set(self):
        with pytest.raises(TypeError, match="Expected a set"):
            ArrayData(np.zeros((4, 1)), on="Omega")
        assert str(ArrayData(np.zeros((4, 1)), on=Omega, noisy=True)) == (
            "an array of shape (4, 1) on Omega, noisy"
        )

    def test_an_expression_fits_the_function(self):
        ExpressionData(sin(Coord(x, 0))).check(f, Instances())
        ExpressionData(0.0).check(v, Instances())
        with pytest.raises(ValueError, match=r"has shape \(\), v has shape \(2,\)"):
            ExpressionData(sin(Coord(x, 0))).check(v, Instances())
        with pytest.raises(ValueError, match="varies in t, which f does not depend on"):
            ExpressionData(Coord(t, 0)).check(f, Instances())
        with pytest.raises(ValueError, match="computed from f"):
            ExpressionData(2 * f).check(f, Instances())

    def test_an_expression_depends_on_its_functions(self):
        assert ExpressionData(nu * sin(Coord(x, 0))).depends_on == (nu,)

    def test_values_drawn_from_a_domain_are_of_a_constant_function(self):
        B = BatchAxes(None)
        instances = Instances()
        DomainData(Interval(nu.variable, 0.1, 1.0), batch=B).check(nu, instances)
        assert instances.batch_axes == (B,) and instances.count(B) is None
        with pytest.raises(ValueError, match="are constant, but f depends on x"):
            DomainData(Interval(Variable("f", dim=1), 0.0, 1.0), batch=B).check(
                f, Instances()
            )
        with pytest.raises(ValueError, match="not of the output nu"):
            DomainData(Interval(t, 0.0, 1.0), batch=B).check(nu, Instances())
        with pytest.raises(ValueError, match="need batch axes"):
            DomainData(Interval(nu.variable, 0.1, 1.0))
        with pytest.raises(TypeError, match="Expected a geometry"):
            DomainData((0.1, 1.0), batch=B)
