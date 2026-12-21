"""How the samples of a learned mapping are laid out."""

# pylint: disable=invalid-name  # names mirror the notation: Omega
import numpy as np
import pytest

from qewton.config import (
    Axes,
    BatchAxes,
    DataConfiguration,
    EllipsisAxes,
    FeatureAxes,
    GeometryAxes,
)
from qewton.equations import (
    TimeVariable,
    AnalysisContext,
    Discretization,
    Domain,
    Eq,
    FunctionData,
    FunctionSymbol,
    PointLayout,
    Problem,
    Range,
    Samples,
    TaskError,
    Variable,
    domain,
    lap,
    learn,
)
from qewton.equations.diagnostics import Severity
from qewton.equations.model import CoordinateAxes, GridSpacing
from qewton.geometries.base import PlaceholderGeometry, Structure
from qewton.geometries.continuous.domains_1d.interval import Interval
from qewton.geometries.discrete.grid_geometry import GridGeometry
from qewton.geometries.discrete.point_cloud import PointCloud
from qewton.geometries.discrete.product_mesh_geometry import ProductDiscreteGeometry

from test_markers import unit_square  # pylint: disable=import-error

x, t = Variable("x", dim=2), TimeVariable()
f = FunctionSymbol(Variable("f", dim=1), x)
u = FunctionSymbol(Variable("u", dim=2), x)  # a vector field
nu = FunctionSymbol(Variable("nu", dim=1), None)  # a parameter
heat = FunctionSymbol(Variable("T", dim=1), x * t)


def context(**arguments):
    return AnalysisContext(learn(**arguments))


def layout(function, **arguments):
    return context(**arguments).sample_layouts[function]


def messages(ctx, severity):
    return [d.message for d in ctx.diagnostics if d.severity is severity]


def grid(n1, n2):
    axes = np.meshgrid(np.linspace(0, 1, n1), np.linspace(0, 1, n2), indexing="ij")
    return GridGeometry(x, np.stack(axes, -1), name="Box")


def times(n, end=2.0):
    return GridGeometry(t, np.linspace(0, end, n)[:, None], name="I")


def cloud(n, seed=0):
    return PointCloud(x, np.random.default_rng(seed).random((n, 2)))


def configured(data, *axes):
    return FunctionData(data, config=DataConfiguration(*axes))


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

    def test_shapes_that_read_as_nothing_are_refused(self):
        with pytest.raises(TaskError, match=r"shape \(7, 3, 4\)") as found:
            learn(inputs={f: np.zeros((5, 7, 3, 4))}, outputs=[u])
        assert "x: (n_x1, n_x2) or (n_x)" in str(found.value)

    def test_samples_reading_both_as_values_and_as_points_are_refused(self):
        with pytest.raises(TaskError, match="read as"):
            learn(inputs=[f], outputs={u: [np.zeros(2), np.zeros((9, 2))]})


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


class TestSides:
    def test_a_learned_mapping_in_its_order(self):
        g = FunctionSymbol(Variable("g", dim=1), x)
        ctx = context(
            inputs={g: np.zeros((3, 4)), f: np.zeros((3, 4))},
            outputs={u: np.zeros((3, 4, 2))},
        )
        sides = ctx.sample_layouts.sides(ctx.task)
        inputs, outputs = sides.inputs, sides.outputs
        assert [l.name for l in inputs] == ["g", "f"]
        assert [l.name for l in outputs] == ["u"]

    def test_varying_functions_are_inputs_and_unknowns_outputs(self):
        problem = Problem((), functions=(nu, f))
        task = problem.task(unknown={f: np.zeros((5, 12))}, varying={nu: np.ones(5)})
        layouts = AnalysisContext(task).sample_layouts
        sides = layouts.sides(task)
        inputs, outputs = sides.inputs, sides.outputs
        assert [l.name for l in inputs] == ["nu"]
        assert [l.name for l in outputs] == ["f"]

    def test_the_components_of_a_vector_field(self):
        assert layout(u, inputs=[f], outputs={u: np.zeros((2, 5, 5, 2))}).components == 2
        assert layout(f, inputs={f: np.zeros((2, 5, 5))}, outputs=[u]).components == 1


class TestLearn:
    def test_all_functions_have_one_number_of_samples(self):
        with pytest.raises(TaskError, match="f has 4, others u: 5"):
            learn(inputs={f: np.zeros((4, 3))}, outputs={u: np.zeros((5, 3, 2))})

    def test_inputs_can_be_placed_too(self):
        Omega = domain(unit_square(name="Omega"))
        task = learn(inputs={f: np.zeros((2, 4))}, outputs=[u], on={f: Omega})
        assert task.data[f].on == Omega and task.data[u].on is None

    def test_a_set_outside_the_inputs_is_refused(self):
        with pytest.raises(TaskError, match="not among the function's inputs"):
            learn(inputs=[nu], outputs=[u], on={nu: Domain("Omega", ambient=x)})

    def test_samples_are_read_once(self):
        data = np.zeros((3, 4))
        task = learn(inputs={f: data}, outputs=[u])
        assert isinstance(task.data[f].value, Samples)
        assert task.data[f].samples.source is data
        assert task.sample_count == 3

    def test_the_report_shows_the_data(self):
        ctx = context(
            inputs={f: np.zeros((3, 8, 8))}, outputs={u: np.zeros((3, 8, 8, 2))}
        )
        report = ctx.report()
        assert "Data\n  f: 3 samples, a 8 × 8 grid" in report


class TestConfiguration:
    """Axes described by a DataConfiguration."""

    def test_time_first_on_a_grid(self):
        clock = times(10)
        found = layout(
            heat,
            inputs=[f],
            outputs={
                heat: configured(
                    np.zeros((3, 10, 4, 5)),
                    BatchAxes(None),
                    GeometryAxes(clock),
                    GeometryAxes(grid(4, 5)),
                )
            },
        )
        assert found.sizes == {(4, 5, 10)}
        assert found.discretization is Discretization.GRID
        assert found.placed and found.structure is Structure.GRID
        assert found.reading.axes.order == (1, 2, 0)
        assert np.allclose(found.reading.axes[t].values(), np.linspace(0, 2, 10))
        assert found.where() == "a 4 × 5 grid of x × 10 grid points of t"

    def test_time_first_at_the_nodes_of_a_mesh(self):
        found = layout(
            heat,
            inputs=[f],
            outputs={
                heat: configured(
                    np.zeros((3, 10, 4, 1)),
                    BatchAxes(3),
                    GeometryAxes(times(10)),
                    GeometryAxes(unit_square()),
                    FeatureAxes(shape=(1,)),
                )
            },
        )
        assert found.sizes == {(4, 10)}
        assert found.discretization is Discretization.POINTS
        assert found.structure is Structure.MESH
        assert found.reading.axes.order == (1, 0, 2)
        assert found.where() == "4 mesh nodes of x × 10 grid points of t"

    def test_components_may_stand_anywhere(self):
        g = FunctionSymbol(Variable("g", dim=2), x)
        data = np.random.default_rng(1).random((3, 2, 12))
        ctx = context(
            inputs={
                g: configured(
                    data,
                    BatchAxes(None),
                    FeatureAxes(shape=(2,)),
                    GeometryAxes(cloud(12)),
                )
            },
            outputs=[u],
        )
        found = ctx.sample_layouts[g]
        assert found.sizes == {(12,)} and found.components == 2
        assert found.reading.axes.order == (1, 0)
        assert np.array_equal(found.reading.arrange(data[0], np), data[0].T)

    def test_a_product_geometry_covers_several_coordinates(self):
        product = ProductDiscreteGeometry([times(10), cloud(7)])
        found = layout(
            heat,
            inputs=[f],
            outputs={
                heat: configured(
                    np.zeros((3, 10, 7)), BatchAxes(None), GeometryAxes(product)
                )
            },
        )
        assert found.sizes == {(7, 10)} and found.reading.axes.order == (1, 0)
        assert found.reading.axes[t].geometry.shape == (10,)
        assert found.reading.axes[x].structure is Structure.POINTS

    def test_a_continuous_geometry_names_the_coordinate_only(self):
        found = layout(
            heat,
            inputs=[f],
            outputs={
                heat: configured(
                    np.zeros((3, 10, 6)),
                    BatchAxes(None),
                    GeometryAxes(Interval(t, 0, 1), shape=(10,)),
                    GeometryAxes(PlaceholderGeometry(x), shape=(None,)),
                )
            },
        )
        assert found.sizes == {(6, 10)}
        assert found.discretization is Discretization.POINTS
        assert not found.placed and not found.positions_known
        assert found.reading.axes[t].values() is None

    def test_the_set_places_what_the_configuration_leaves_open(self):
        Omega = domain(unit_square(name="Omega"))
        config = DataConfiguration(
            BatchAxes(None),
            GeometryAxes(times(10)),
            GeometryAxes(PlaceholderGeometry(x), shape=(None,)),
        )
        found = layout(
            heat,
            inputs=[f],
            outputs={heat: FunctionData(np.zeros((3, 10, 4)), on=Omega, config=config)},
        )
        assert found.placed and found.on == Omega
        assert found.reading.axes[x].geometry is Omega.geometry
        ctx = context(
            inputs=[f],
            outputs={heat: FunctionData(np.zeros((3, 10, 9)), on=Omega, config=config)},
        )
        assert not ctx.sample_layouts[heat].placed
        assert any(
            "along x, which have shape (x: (4,))" in m
            for m in messages(ctx, Severity.WARNING)
        )

    def test_a_fixed_array_needs_no_mesh_of_its_set_with_a_geometry(self):
        Omega = Domain("Omega", ambient=x)
        T = FunctionSymbol(Variable("T", dim=1), x)
        problem = Problem((Eq(-lap(T, x), f).on(Omega),))
        with pytest.raises(TaskError, match="give a mesh"):
            problem.task(fixed={f: np.ones(8)})
        task = problem.task(fixed={f: configured(np.ones(8), GeometryAxes(cloud(8)))})
        assert "axes (x)" in str(task)

    def test_the_task_shows_the_axes(self):
        task = learn(
            inputs=[f],
            outputs={
                heat: configured(
                    np.zeros((3, 10, 7)),
                    BatchAxes(None),
                    GeometryAxes(times(10)),
                    GeometryAxes(cloud(7)),
                )
            },
        )
        assert "axes (batch, t, x)" in str(task)

    @pytest.mark.parametrize(
        ("axes", "match"),
        [
            ((BatchAxes(None), GeometryAxes(cloud(7))), "no GeometryAxes for t"),
            (
                (BatchAxes(None), GeometryAxes(times(10)), GeometryAxes(times(7))),
                "t has more than one GeometryAxes",
            ),
            (
                (
                    BatchAxes(None),
                    GeometryAxes(times(10)),
                    GeometryAxes(cloud(7)),
                    GeometryAxes(cloud(7)),
                ),
                "x has more than one GeometryAxes",
            ),
            (
                (
                    BatchAxes(None),
                    GeometryAxes(times(10)),
                    GeometryAxes(PointCloud(Variable("y", dim=2), np.zeros((7, 2)))),
                ),
                "does not depend on y",
            ),
            (  # observations without BatchAxes are one observation
                (GeometryAxes(times(10)), GeometryAxes(cloud(7))),
                r"has shape \(3, 10, 7\)",
            ),
            ((BatchAxes(), GeometryAxes(times(10)), GeometryAxes(cloud(7))), "one axis"),
            (
                (BatchAxes(None), GeometryAxes(times(10)), BatchAxes(None)),
                "BatchAxes of its DataConfiguration come first",
            ),
            (
                (BatchAxes(None), GeometryAxes(times(10)), GeometryAxes(cloud(9))),
                r"gives \(t: 10, x: 9\)",
            ),
            (
                (BatchAxes(4), GeometryAxes(times(10)), GeometryAxes(cloud(7))),
                "3 samples, but the BatchAxes",
            ),
            (
                (
                    BatchAxes(None),
                    GeometryAxes(times(10)),
                    GeometryAxes(cloud(7)),
                    FeatureAxes(shape=(2,)),
                ),
                "scalar output",
            ),
            ((BatchAxes(None), EllipsisAxes()), "ellipsis"),
            ((BatchAxes(None), Axes(10), GeometryAxes(cloud(7))), "GeometryAxes or a"),
            (
                (BatchAxes(None), GeometryAxes(shape=(10,)), GeometryAxes(cloud(7))),
                "without a coordinate",
            ),
            (
                (
                    BatchAxes(None),
                    GeometryAxes(times(10)),
                    GeometryAxes(PlaceholderGeometry(x), shape=(1, 7, 1)),
                ),
                "2 axes for a grid or one for a list of points",
            ),
            (
                (
                    BatchAxes(None),
                    GeometryAxes(times(10), shape=(9,)),
                    GeometryAxes(cloud(7)),
                ),
                r"lengths \(9,\), but its geometry has points of shape \(10,\)",
            ),
        ],
    )
    def test_configurations_that_do_not_fit_are_refused(self, axes, match):
        with pytest.raises(TaskError, match=match):
            learn(inputs=[f], outputs={heat: configured(np.zeros((3, 10, 7)), *axes)})

    def test_a_single_value_has_no_batch_axes(self):
        T = FunctionSymbol(Variable("T", dim=1), x)
        problem = Problem((Eq(-lap(T, x), f).on(Domain("Omega", ambient=x)),))
        with pytest.raises(TaskError, match="takes a single value"):
            problem.task(
                fixed={f: configured(np.ones(8), BatchAxes(None), GeometryAxes(cloud(8)))}
            )

    def test_only_arrays_have_a_configuration(self):
        config = DataConfiguration(BatchAxes(None))
        with pytest.raises(TaskError, match="its value is no array"):
            learn(inputs={nu: FunctionData(Range(0, 1), config=config)}, outputs=[u])
        with pytest.raises(TypeError, match="must be a DataConfiguration"):
            FunctionData(np.zeros(3), config=(BatchAxes(None),))


class TestReadingOrder:
    """Data without a configuration is read in the order of the inputs."""

    def test_several_coordinates_are_noted(self):
        ctx = context(inputs=[f], outputs={heat: np.zeros((3, 7, 10))})
        assert any(
            "read in the order of its inputs (x, t)" in m
            for m in messages(ctx, Severity.INFO)
        )

    def test_one_coordinate_or_a_configuration_is_not(self):
        plain = context(inputs={f: np.zeros((3, 7))}, outputs=[u])
        assert not any("order of its inputs" in m for m in messages(plain, Severity.INFO))
        given = context(
            inputs=[f],
            outputs={
                heat: configured(
                    np.zeros((3, 7, 10)),
                    BatchAxes(None),
                    GeometryAxes(cloud(7)),
                    GeometryAxes(times(10)),
                )
            },
        )
        assert not any("order of its inputs" in m for m in messages(given, Severity.INFO))


class TestCoordinateAxes:
    """The axes of a sample along each coordinate, with the geometry they sit at."""

    @staticmethod
    def blocks(found):
        return [
            (str(c.coordinate.name), c.shape, type(c.geometry).__name__)
            for c in found.coordinate_axes()
        ]

    def test_from_a_configuration(self):
        product = ProductDiscreteGeometry([times(10), cloud(7)])
        data = configured(np.zeros((3, 10, 7)), BatchAxes(None), GeometryAxes(product))
        found = layout(heat, inputs=[f], outputs={heat: data})
        assert self.blocks(found) == [
            ("x", (7,), "PointCloud"),
            ("t", (10,), "GridGeometry"),
        ]

    def test_from_the_set_the_samples_lie_on(self):
        Omega = domain(unit_square(name="Omega"))
        found = layout(u, inputs=[f], outputs={u: np.zeros((5, 4, 2))}, on={u: Omega})
        assert self.blocks(found) == [("x", (4,), "MeshGeometry")]

    def test_a_grid_without_a_geometry(self):
        found = layout(heat, inputs=[f], outputs={heat: np.zeros((3, 8, 8, 20))})
        assert self.blocks(found) == [("x", (8, 8), "NoneType"), ("t", (20,), "NoneType")]

    def test_points_of_several_coordinates_do_not_split(self):
        found = layout(heat, inputs=[f], outputs={heat: np.zeros((3, 100, 20))})
        assert found.coordinate_axes() is None

    def test_values_and_samples_of_different_sizes_have_none(self):
        assert layout(nu, inputs={nu: np.ones(5)}, outputs=[u]).coordinate_axes() is None
        data = [np.zeros((n, 2)) for n in (10, 12)]
        assert layout(u, inputs=[f], outputs={u: data}).coordinate_axes() is None


class TestGridSpacing:
    def axes(self, geometry=None):
        found = CoordinateAxes(x, (4, 5), Discretization.GRID)
        return found if geometry is None else found.placed_at(geometry)

    def test_even_and_uneven(self):
        assert self.axes(grid(4, 5)).spacing is GridSpacing.EVEN
        ticks = np.meshgrid(
            np.linspace(0, 1, 4) ** 2, np.linspace(0, 1, 5), indexing="ij"
        )
        uneven = GridGeometry(x, np.stack(ticks, -1))
        assert self.axes(uneven).spacing is GridSpacing.UNEVEN

    def test_without_a_geometry_or_a_grid(self):
        assert self.axes().spacing is GridSpacing.UNKNOWN
        assert CoordinateAxes(x, (9,), Discretization.POINTS).spacing is None

    def test_the_worst_of_several(self):
        even, uneven, unknown = GridSpacing.EVEN, GridSpacing.UNEVEN, GridSpacing.UNKNOWN
        assert GridSpacing.worst([even, unknown]) is unknown
        assert GridSpacing.worst([unknown, uneven, even]) is uneven
        assert GridSpacing.worst([]) is None


class TestPointLayout:
    """The points of the discrete geometries of a set, and how they are connected."""

    def test_a_mesh_times_a_grid_is_a_mesh(self):
        Omega = domain(unit_square(name="Omega"))
        found = PointLayout.of(Omega * domain(times(10)))
        assert found is not None and found.shape == (4, 10)
        assert found.structure is Structure.MESH
        product = ProductDiscreteGeometry([unit_square(), times(10)])
        assert found.structure is product.structure

    def test_products_connect_like_their_factors(self):
        grid_, points, mesh = Structure.GRID, Structure.POINTS, Structure.MESH
        assert Structure.of_product([grid_, grid_]) is grid_
        assert Structure.of_product([points, points]) is points
        assert Structure.of_product([grid_, mesh]) is mesh
        assert Structure.of_product([grid_, points]) is mesh

    def test_a_set_without_a_discrete_geometry_has_none(self):
        assert PointLayout.of(Domain("Omega", ambient=x)) is None
