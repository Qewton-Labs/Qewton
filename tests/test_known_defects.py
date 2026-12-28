"""Known defects of the core, one test each for the behaviour that is expected.

Every test is a strict xfail: it fails today by its assertion, and the run
reports it as soon as the behaviour is right, so that the mark (or the test,
where the package has a better place for it) is removed with the fix. Causes
and proposed fixes are in `docs/ARCHITECTURE_FINDINGS.md`, by the number in
the reason of each mark.
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import threading
from pathlib import Path
from typing import Annotated

import numpy as np
import pytest
import torch

import qewton
import qewton.algorithms.building_blocks as bb
from qewton.algorithms.building_blocks.array_operations import Slice
from qewton.algorithms.building_blocks.derivatives import Gradient
from qewton.algorithms.building_blocks.math import Add, Mean, Multiply, Square
from qewton.algorithms.dl_models.fcn import FCN
from qewton.backends import TensorType, backend_named, use_backend
from qewton.config.axes import Axes, BatchAxes, EllipsisAxes, FeatureAxes, GeometryAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.dtypes import Complex64, Float32, Float64
from qewton.config.errors import DataConfigMismatchError
from qewton.config.matching import Matching
from qewton.config.variables import Variable
from qewton.constraints import MSEConstraint
from qewton.data.dataloaders.data_loader import DataLoader
from qewton.data.dataloaders.sampler.grid_sampler import GridSampler
from qewton.data.dataloaders.sampler.random_sampler import RandomUniformSampler
from qewton.data.datasets.array_data.base import ArrayLikeDataSet
from qewton.geometries import GridGeometry, Interval, Mesh, MeshGeometry
from qewton.geometries.base import DiscreteGeometry, Structure
from qewton.graphs.graphs import Graph
from qewton.graphs.nodes import Node
from qewton.optim import (
    SGD,
    Adam,
    ContinuousHyperparameter,
    DiscreteHyperparameter,
    GraphBasedTrainer,
    GridSearchTuner,
    LBFGS,
    OptimizationPhase,
)
from qewton.optim.base import EvaluationPhase

TRAIN, VALIDATION = EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION
X, U, Y = Variable("x", 1), Variable("u", 1), Variable("y", 1)
needs_jax = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="needs JAX"
)


def defect(number: str, reason: str):
    """A strict xfail of finding `number`, failing by its assertion."""
    return pytest.mark.xfail(
        strict=True, raises=AssertionError, reason=f"{number}: {reason}"
    )


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    """Trainings write their results below the test's own directory."""
    monkeypatch.chdir(tmp_path)


def data_set(*items: tuple[torch.Tensor, Variable]) -> ArrayLikeDataSet:
    """A data set of tensors [samples, components], each with its Variable."""
    return ArrayLikeDataSet(
        [values for values, _ in items],
        [
            DataConfiguration(BatchAxes(len(v)), FeatureAxes(variable))
            for v, variable in items
        ],
    )


def network(inputs: Variable, outputs: Variable, hidden=4, name: str = "FCN") -> FCN:
    return FCN(
        in_neurons=inputs,
        hidden_neurons=hidden,
        out_neurons=outputs,
        n_hidden_layers=1,
        activation=bb.Tanh,
        name=name,
    )


def fit_graph(
    loader: DataLoader, *models: Node, constraint: Node | None = None
) -> tuple[Graph, Node]:
    """loader -> models in a row -> mean squared error against the second output."""
    constraint = constraint or MSEConstraint(name="mse")
    graph = Graph()
    graph.connect(loader.output_ports[0], models[0].input_ports[0])
    for first, second in zip(models, models[1:]):
        graph.connect(first, second)
    graph.connect(models[-1].output_ports[0], constraint.input_ports[0])
    graph.connect(loader.output_ports[1], constraint.input_ports[1])
    return graph, constraint


def merged(first: Axes, second: Axes) -> bool:
    """Whether matching takes two axes for one."""
    matching = Matching()
    configs = [
        matching.place(key, {"port": DataConfiguration(axes)})["port"]
        for key, axes in (("first", first), ("second", second))
    ]
    try:
        configs[0].merge(configs[1])
    except DataConfigMismatchError:
        return False
    return True


# region: Training and tuning


@defect("F1", "every constraint evaluated in training is optimized")
def test_only_training_objectives_are_optimized():
    loader = DataLoader(data_set((torch.ones(8, 1), Y)), 8)
    weight = bb.ParameterNode((1, 1), initial_value=torch.zeros(1, 1))
    zero, prediction = Multiply(), Add()
    zero.input_ports[1].default = 0.0
    objective, metric = MSEConstraint(name="objective"), MSEConstraint(name="metric")
    metric.input_ports[1].default = (
        5.0  # the metric compares with 5, the objective with 1
    )
    graph = Graph()
    graph.connect(loader.output_ports[0], zero.input_ports[0])
    graph.connect(zero.output_ports[0], prediction.input_ports[0])
    graph.connect(weight.output_ports[0], prediction.input_ports[1])
    graph.connect(prediction.output_ports[0], objective.input_ports[0])
    graph.connect(loader.output_ports[0], objective.input_ports[1])
    graph.connect(prediction.output_ports[0], metric.input_ports[0])
    GraphBasedTrainer(OptimizationPhase(SGD(), 0.1, 200), [graph], [objective]).run(
        show_progress=False
    )
    assert float(weight.trainable_parameters.values()[0]) == pytest.approx(1.0, abs=1e-3)


@defect("F2", "hyperparameters are addressed by name")
def test_a_trial_sets_only_the_tuned_hyperparameter():
    loader = DataLoader(data_set((torch.rand(8, 1), X), (torch.rand(8, 1), U)), 4)
    graph, constraint = fit_graph(loader, network(X, U))
    adam = OptimizationPhase(Adam(), ContinuousHyperparameter((1e-4, 1e-2), 1e-3), 1)
    lbfgs = OptimizationPhase(LBFGS(), 1.0, 1)
    trainer = GraphBasedTrainer([adam, lbfgs], [graph], [constraint])
    trainer.set_hyperparameter({adam.lr.name: 5e-3})
    assert (adam.lr.value, lbfgs.lr.value) == (5e-3, 1.0)


@defect("F3", "the results table looks a constraint up among names")
def test_tuning_results_list_the_validation_loss(capsys):
    target = torch.cat(
        [torch.zeros(20, 1), torch.ones(20, 1)]
    )  # training targets 0, validation targets 1
    loader = DataLoader(
        data_set((target * 0, X), (target, U)),
        20,
        splitting_ratio=(0.5, 0.5, 0.0),
        shuffle_data=False,
    )
    width = DiscreteHyperparameter((4, 8), 4, default_grid=[4, 8], name="width")
    graph, constraint = fit_graph(loader, network(X, U, hidden=width))
    trainer = GraphBasedTrainer(
        OptimizationPhase(Adam(), 0.01, 200), [graph], [constraint], validation_interval=1
    )
    GridSearchTuner(
        trainer,
        [constraint],
        trial_number=2,
        use_multiprocessing=False,
        save_path="tuned",
    ).run()
    (table,) = Path("tuned").rglob("*.csv")
    with open(table) as file:
        rows = list(csv.DictReader(file))
    assert all(float(row["mse"]) == pytest.approx(1.0, abs=0.1) for row in rows)


@defect("F4", "a validation runs the graph once, on one batch")
def test_a_validation_sees_every_validation_sample(monkeypatch):
    values = torch.arange(40.0)[:, None]
    loader = DataLoader(
        data_set((values, X), (values * 0, U)),
        5,
        splitting_ratio=(0.5, 0.5, 0.0),
        shuffle_seed=0,
    )
    seen, forward = [], DataLoader.forward

    def watched(self):
        batch = forward(self)
        if self.mode is VALIDATION:
            seen.extend(batch[0].ravel().tolist())
        return batch

    monkeypatch.setattr(DataLoader, "forward", watched)
    graph, constraint = fit_graph(loader, network(X, U))
    GraphBasedTrainer(OptimizationPhase(SGD(), 0.0, 1), [graph], [constraint]).run(
        show_progress=False
    )
    assert len(set(seen)) == 20


@defect("F5", "a relative loss divides point by point")
def test_a_relative_loss_bears_zeros_of_the_target():
    target = torch.sin(torch.linspace(0, torch.pi, 65))[None, :, None].repeat(2, 1, 1)
    target[:, [0, -1]] = 0.0  # homogeneous Dirichlet values
    constraint = MSEConstraint(relative=True)
    error = constraint(target + 0.01, target)
    # 1e-3 for the MSE divided by the variance of the target, 2e-4 for the
    # squared relative L2 error
    assert float(error) < 1e-2


@defect("F8", "a GraphNode ignores its own state")
def test_a_fixed_model_is_not_trained():
    features = Variable("h", 3)
    loader = DataLoader(data_set((torch.rand(8, 1), X), (torch.rand(8, 1), U)), 4)
    fixed, trained = network(X, features, name="fixed"), network(
        features, U, name="trained"
    )
    graph, constraint = fit_graph(loader, fixed, trained)
    graph.setup()
    fixed.fix_node_state()
    before = [value.detach().clone() for value in fixed.trainable_parameters.values()]
    GraphBasedTrainer(OptimizationPhase(Adam(), 0.01, 5), [graph], [constraint]).run(
        show_progress=False
    )
    assert all(
        torch.equal(a, b) for a, b in zip(before, fixed.trainable_parameters.values())
    )


# endregion
# region: What belongs to a place or a run


class Given(Node):
    """Gives `value` described by `config`."""

    def __init__(self, value: torch.Tensor, config: DataConfiguration) -> None:
        self.value, self.config = value, config
        super().__init__()

    def forward(self) -> Annotated[TensorType, lambda node: node.config]:
        return self.value


@defect("F6", "a constant given while tracking is kept at the port of the node")
def test_a_constant_belongs_to_its_graph():
    scale, graphs = Multiply(), []
    for factor in (2.0, 3.0):
        source, graph = (
            Given(torch.ones(2, 1), DataConfiguration(BatchAxes(2), FeatureAxes(X))),
            Graph(),
        )
        with graph.tracker(0):
            scale(source(), factor)
        graph.setup()
        graphs.append(graph)
    graphs[0].run()
    assert graphs[0].value_of(scale.output_ports[0]).tolist() == [[2.0], [2.0]]


@defect("F7", "a Slice keeps the columns of the place matched last (PL3)")
def test_the_columns_of_a_variable_belong_to_their_graph():
    t, take = Variable("t", 1), Slice(X)
    graphs = []
    for variable, value in ((X * t, [[1.0, 10.0]]), (t * X, [[10.0, 1.0]])):
        graph = Graph()
        graph.connect(
            Given(
                torch.tensor(value),
                DataConfiguration(BatchAxes(1), FeatureAxes(variable)),
            ),
            take,
        )
        graph.setup()
        graphs.append(graph)
    graphs[0].run()
    assert graphs[0].value_of(take.output_ports[0]).tolist() == [[1.0]]


@defect("F9", "derivatives at every point do not check that the points are apart")
def test_a_derivative_at_every_point_through_coupled_points():
    sampler, mean, product, gradient = (
        GridSampler(Interval(X, 0.0, 1.0), 5),
        Mean(),
        Multiply(),
        Gradient(),
    )
    graph = Graph()
    graph.connect(sampler.output_ports[0], mean.input_ports[0])
    graph.connect(sampler.output_ports[0], product.input_ports[0])
    graph.connect(mean.output_ports[0], product.input_ports[1])  # u = x * mean(x)
    graph.connect(product.output_ports[0], gradient.input_ports[0])
    graph.connect(sampler.output_ports[0], gradient.input_ports[1])
    try:
        graph.setup()
    except ValueError:
        return  # refused when planning
    graph.run(TRAIN)
    x = graph.value_of(sampler.output_ports[0]).detach().ravel()
    expected = torch.func.jacrev(lambda z: z * z.mean())(x).diagonal()
    assert torch.allclose(graph.value_of(gradient.output_ports[0]).ravel(), expected)


@defect("F10", "the order of a run without a phase shares its memory with the splits")
def test_runs_without_a_phase_keep_the_splits():
    loader = DataLoader(
        data_set((torch.arange(20.0)[:, None], X)),
        5,
        splitting_ratio=(0.5, 0.5, 0.0),
        shuffle_seed=0,
    )
    validation = set(loader._permutation_splits[VALIDATION].tolist())
    graph = Graph()
    graph.add_node(loader)
    graph.setup()
    for _ in range(5):
        graph.run()
    assert set(loader._permutation_splits[VALIDATION].tolist()) == validation


@defect("F12", "the points of a run are kept in the geometry of the sampler")
def test_the_points_of_a_graph_belong_to_its_values():
    sampler, graphs = RandomUniformSampler(Interval(X, 0.0, 1.0), 4), []
    for seed in (0, 1):
        graph, square = Graph(), Square()
        graph.connect(sampler, square)
        graph.seed(seed)
        graph.setup()
        graph.run(TRAIN)
        graphs.append((graph, square.output_ports[0]))
    graph, port = graphs[0]
    points = graph.config_of(port).geometry_axes.geometry.discretization_points
    assert torch.allclose(graph.value_of(port), points**2)


@defect("F18", "a DataLoader repeats only the batch of its last step (RU4)")
def test_runs_of_one_step_repeat_one_batch():
    loader = DataLoader(data_set((torch.arange(12.0)[:, None], X)), 3, shuffle_seed=0)
    graph = Graph()
    graph.add_node(loader)
    graph.setup()
    batches = {}
    for step in (0, 1, 0, 1):
        graph.run(TRAIN, step=step)
        batches.setdefault(step, []).append(
            graph.value_of(loader.output_ports[0]).ravel().tolist()
        )
    assert all(first == again for first, again in batches.values())


@defect("F19", "tracking is a flag of the process")
def test_tracking_is_local_to_its_thread():
    square, tracked, computed, results = (
        Square(),
        threading.Event(),
        threading.Event(),
        [],
    )

    def compute() -> None:
        tracked.wait(5)
        results.append(square(torch.tensor([3.0])))
        computed.set()

    thread = threading.Thread(target=compute)
    thread.start()
    with Graph().tracker():
        tracked.set()
        computed.wait(5)
    thread.join()
    assert isinstance(results[0], torch.Tensor)


# endregion
# region: Meshes on ports


class VertexSum(Node):
    """The sum of the vertex coordinates of the mesh it gets."""

    def forward(self, mesh: Mesh) -> TensorType:
        return self.backend.math.sum(mesh.vertices)


class MeshSource(Node):
    def __init__(self, mesh: Mesh) -> None:
        self.mesh = mesh
        super().__init__()

    def forward(self) -> Mesh:
        return self.mesh


@needs_jax
@defect("F11", "a mesh on a port is a constant of the compiled program")
def test_a_compiled_run_follows_a_mesh_that_moves():
    jax = backend_named("jax")
    with use_backend(jax):
        mesh, total, graph = Mesh(np.zeros((3, 2)), [[0, 1, 2]]), VertexSum(), Graph()
        graph.connect(MeshSource(mesh), total)
        graph.setup()
        graph.run(compiled=True)
        mesh.vertices = mesh.vertices + 1.0
        graph.run(compiled=True)
    assert float(graph.value_of(total.output_ports[0])) == 6.0


# endregion
# region: Declarations and matching


@defect("F13", "the sizes of the data overwrite the declared ones")
@pytest.mark.parametrize(
    "declared, shape",
    [
        (
            lambda: DataConfiguration(BatchAxes(None), FeatureAxes(Variable("v", 3))),
            (10, 5),
        ),
        (
            lambda: DataConfiguration(
                BatchAxes(None),
                GeometryAxes(GridGeometry(X, torch.linspace(0, 1, 64)[:, None])),
                FeatureAxes(U),
            ),
            (10, 32, 1),
        ),
    ],
    ids=["components", "points"],
)
def test_data_is_checked_against_its_declaration(declared, shape):
    config = declared()
    try:
        ArrayLikeDataSet(torch.zeros(shape), config)
    except ValueError:
        return
    raise AssertionError(f"Data of shape {shape} was accepted for {config}.")


@defect("F13", "a data set writes the sizes of its data into the given configuration")
def test_a_data_set_leaves_its_declaration_unchanged():
    batch = BatchAxes(None)
    training = ArrayLikeDataSet(
        torch.zeros(20, 1), DataConfiguration(batch, FeatureAxes(X))
    )
    ArrayLikeDataSet(
        torch.zeros(7, 1), DataConfiguration(batch, FeatureAxes(X))
    )  # e.g. the test data
    assert training.data_configs[0].shape == (20, 1)


@defect("F14", "samples have no identity in matching")
def test_batches_drawn_in_two_orders_do_not_match():
    values = torch.arange(12.0)[:, None]
    first, second = (
        DataLoader(data_set((values, X)), 4, shuffle_seed=seed) for seed in (0, 1)
    )
    constraint, graph = MSEConstraint(), Graph()
    graph.connect(first.output_ports[0], constraint.input_ports[0])
    try:
        graph.connect(second.output_ports[0], constraint.input_ports[1])
    except DataConfigMismatchError:
        return
    raise AssertionError("Samples drawn independently are compared one by one.")


@defect("F15", "a DataLoader drops the element dtype of its data set")
def test_a_loader_keeps_the_element_dtype_of_its_data():
    config = DataConfiguration(BatchAxes(8), FeatureAxes(X), element_dtype=Float64)
    loader = DataLoader(
        ArrayLikeDataSet(torch.zeros(8, 1, dtype=torch.float64), config), 4
    )
    assert loader.output_ports[0].data_configuration.element_dtype is Float64


ELLIPSIS, SHARED = EllipsisAxes(), DataConfiguration(EllipsisAxes())


class Same(Node):
    def forward(
        self, x: Annotated[TensorType, DataConfiguration(ELLIPSIS)]
    ) -> Annotated[TensorType, DataConfiguration(ELLIPSIS)]:
        return x


class TakesFloats(Node):
    def forward(
        self, x: Annotated[TensorType, DataConfiguration(EllipsisAxes()), Float32]
    ) -> TensorType:
        return x


class TwoDtypes(Node):
    def forward(
        self, x: Annotated[TensorType, SHARED, Float32]
    ) -> Annotated[TensorType, SHARED, Complex64]:
        return x


class ComplexSource(Node):
    def forward(
        self,
    ) -> Annotated[
        TensorType, DataConfiguration(BatchAxes(2), FeatureAxes(X)), Complex64
    ]:
        return torch.ones(2, 1, dtype=torch.complex64)


@defect("F15", "element dtypes are matched per edge, not through a node")
def test_the_element_dtype_passes_through_an_elementwise_node():
    graph, same = Graph(), Same()
    try:
        graph.connect(ComplexSource(), same)
        graph.connect(same, TakesFloats())
        graph.setup()
    except DataConfigMismatchError:
        return
    raise AssertionError("Complex values reach a port of float32 values.")


@defect("F15", "a configuration object of two ports holds the dtype of the last one")
def test_ports_sharing_a_configuration_keep_their_dtypes():
    node = TwoDtypes()
    assert node.input_ports[0].data_configuration.element_dtype is Float32


@defect("F16", "a geometry without a Variable is taken for a placeholder")
def test_edges_are_no_vertices():
    class Edges(DiscreteGeometry):
        structure, topological_dim, cells = Structure.POINTS, 0, None

    mesh = MeshGeometry(
        Variable("x", 2), Mesh([[0, 0], [1, 0], [0, 1], [1, 1]], [[0, 1, 2], [1, 3, 2]])
    )
    edges = Edges(shape=(4,), dim=2, discretization_points=torch.rand(4, 2))
    assert not merged(GeometryAxes(mesh), GeometryAxes(edges))


@defect("F16", "geometries are compared by identity, Variables by value")
def test_equal_geometries_match():
    first, second = (
        GridGeometry(Variable("x", 1), torch.linspace(0, 1, 8)[:, None]) for _ in range(2)
    )
    assert merged(GeometryAxes(first), GeometryAxes(second))


@defect("F17", "only attributes that are hyperparameters themselves are found")
def test_hyperparameters_in_a_list_are_found():
    class Layers(Node):
        def __init__(self) -> None:
            self.sizes = [
                DiscreteHyperparameter((8, 64), 8, name=name)
                for name in ("first", "second")
            ]
            super().__init__()

        def forward(self) -> None:
            pass

    assert [hp.name for hp in Layers().hyperparameters] == ["first", "second"]


# endregion
# region: Structure


@defect("F20", "geometries hold their points in float32")
def test_a_mesh_keeps_the_precision_of_its_vertices():
    vertices = torch.tensor([[0.0, 0.0], [1 / 3, 0.0], [0.0, 1 / 3]], dtype=torch.float64)
    assert Mesh(vertices, [[0, 1, 2]]).vertices.dtype is torch.float64


@defect(
    "F21",
    "algorithms, constraints, data, graphs, optim and visualization import each other",
)
def test_packages_depend_in_one_direction():
    root = Path(qewton.__file__).parent
    imports: dict[str, set[str]] = {}
    for file in root.rglob("*.py"):
        package = file.relative_to(root).parts[0]
        if package.endswith(".py"):
            continue
        for statement in ast.parse(
            file.read_text()
        ).body:  # imports of the module, not of functions
            if isinstance(statement, ast.ImportFrom) and (
                statement.module or ""
            ).startswith("qewton."):
                imports.setdefault(package, set()).add(statement.module.split(".")[1])
    left = {package: used & set(imports) - {package} for package, used in imports.items()}
    while free := [package for package, used in left.items() if not used & set(left)]:
        for package in free:
            del left[package]
    assert (
        not left
    ), f"There is no order of {sorted(left)} in which each imports only earlier ones."


# endregion
