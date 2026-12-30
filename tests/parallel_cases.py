"""What the ranks of the tests of placed runs (`test_matrix_placed_runs`,
`test_matrix_placed_training`) run. Kept apart from the
tests: every rank imports this module, so it imports no backend library at
import time."""


def gpus() -> int:
    """The number of GPUs of this machine."""
    from qewton.backends.torch.base import TorchBackend

    return len(TorchBackend.available_devices()) - 1


def _graphs(backend):
    import numpy as np

    import qewton
    from qewton.config.axes import FeatureAxes, GeometryAxes
    from qewton.geometries import Rectangle

    X, U = qewton.Variable("x", 2), qewton.Variable("u", 1)
    rng = np.random.default_rng(0)

    def loader(n, *arrays):
        configs = [qewton.DataConfiguration(qewton.BatchAxes(n), *axes) for axes, _ in arrays]
        values = [
            backend.build_tensor(rng.normal(size=(n, *sizes)).astype(np.float32), qewton.Float32, qewton.cpu)
            for _, sizes in arrays
        ]
        return qewton.DataLoader(
            qewton.ArrayLikeDataSet(values, configs), batch_size=8, splitting_ratio=(0.5, 0.5, 0.0),
            shuffle_seed=0,
        )

    def supervised(model, data):
        # The second constraint is no training objective: a trainer validates it.
        graph, constraint = qewton.Graph(), qewton.MSEConstraint(name="fit")
        validated = qewton.MSEConstraint(name="validated")
        graph.connect(data.output_ports[0], model.input_ports[0])
        for each in (constraint, validated):
            graph.connect(model.output_ports[0], each.input_1)
            graph.connect(data.output_ports[1], each.input_2)
        return graph, constraint.output_ports[0]

    def fcn_data():
        model = qewton.FCN(in_neurons=X, hidden_neurons=8, out_neurons=U, n_hidden_layers=1)
        return supervised(model, loader(32, ([FeatureAxes(X)], [2]), ([FeatureAxes(U)], [1])))

    def numpy_data():
        # two nodes computing in NumPy between two models
        from host_nodes import Cubic, Square

        from qewton.backends.numpy.base import NumPyBackend
        from qewton.graphs.control_nodes.graph_node import FromFunctionNode

        H = qewton.Variable("h", 2)
        first = qewton.FCN(in_neurons=X, hidden_neurons=8, out_neurons=H, n_hidden_layers=1, name="first")
        last = qewton.FCN(in_neurons=H, hidden_neurons=8, out_neurons=U, n_hidden_layers=1, name="last")
        cubic, square = Cubic(NumPyBackend), Square(NumPyBackend)
        model = FromFunctionNode(lambda x: last(square(cubic(first(x)))), name="model", convert=True)
        return supervised(model, loader(32, ([FeatureAxes(X)], [2]), ([FeatureAxes(U)], [1])))

    def cnn_data():
        axes = lambda: [FeatureAxes(shape=(2,)), GeometryAxes(shape=(4, 4))]  # noqa: E731
        model = qewton.CNN(in_channels=2, hidden_channels=4, out_channels=2, n_hidden_layers=1, kernel_size=(3, 3))
        return supervised(model, loader(32, (axes(), [2, 4, 4]), (axes(), [2, 4, 4])))

    def fno_data():
        # complex parameters next to real ones
        axes = lambda: [FeatureAxes(shape=(1,)), GeometryAxes(shape=(8, 8))]  # noqa: E731
        model = qewton.FNO(n_modes=(4, 4), in_channels=1, out_channels=1, hidden_channels=4, n_layers=1,
                           positional_embedding=None, use_channel_mlp=False, lifting_channel_ratio=0)
        return supervised(model, loader(32, (axes(), [1, 8, 8]), (axes(), [1, 8, 8])))

    def pinn(sampler=qewton.GridSampler):
        model = qewton.FCN(in_neurons=X, hidden_neurons=8, out_neurons=U, n_hidden_layers=1)

        def residual(u: U, x: X):  # type: ignore[valid-type]
            return u.laplacian(x) + 1.0

        pipeline = qewton.PINNPipeline(
            sampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), n_points=16), [model],
            residual=residual,
        )
        return pipeline, pipeline.constraint.output_ports[0]

    return {
        "fcn-data": fcn_data,
        "numpy-data": numpy_data,
        "cnn-data": cnn_data,
        "fno-data": fno_data,
        "pinn": pinn,
        "pinn-random": lambda: pinn(qewton.RandomUniformSampler),
    }


def losses(backend, name: str, devices: list, compiled: bool = False) -> dict:
    """The loss of graph `name` in two runs per phase, placed on `devices`
    (one device: a run of its own), compiled or not, as NumPy by phase."""
    import numpy as np

    from qewton.backends import use_backend
    from qewton.config.devices import DataParallel
    from qewton.optim.base import EvaluationPhase

    with use_backend(backend):
        graph, loss = _graphs(backend)[name]()
        graph.seed(0)
        graph.setup()
        graph.to(devices[0] if len(devices) == 1 else DataParallel(devices))
        seen = {}
        for mode in (EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION):
            seen[mode.name] = []
            for _ in range(2):
                graph.run(mode, compiled=compiled)
                seen[mode.name].append(np.asarray(backend.to_numpy(graph.value_of(loss))))
    return seen


def whole_values(backend, devices: list) -> dict:
    """The value at the first input of the loss (the model's output, divided
    on several ranks) after a validation run of every graph of `NAMES`,
    uncompiled and compiled, placed on `devices`, as NumPy by (name,
    compiled)."""
    import numpy as np

    from qewton.backends import use_backend
    from qewton.config.devices import DataParallel
    from qewton.optim.base import EvaluationPhase

    seen = {}
    with use_backend(backend):
        for name in NAMES:
            for compiled in (False, True):
                graph, loss = _graphs(backend)[name]()
                graph.seed(0)
                graph.setup()
                graph.to(devices[0] if len(devices) == 1 else DataParallel(devices))
                port = loss.node.input_ports[0]
                graph.run(EvaluationPhase.VALIDATION, compiled=compiled, keep=[port, loss])
                seen[name, compiled] = np.asarray(backend.to_numpy(graph.value_of(port)))
    return seen


#: The graphs every rank runs.
NAMES = ("fcn-data", "numpy-data", "cnn-data", "fno-data", "pinn")


def all_losses(backend, devices: list) -> dict:
    """`losses` of every graph of `NAMES`, uncompiled and compiled, by
    (name, compiled)."""
    return {(name, compiled): losses(backend, name, devices, compiled) for name in NAMES for compiled in (False, True)}


def drawn_points(backend, devices: list):
    """The points the random sampler of "pinn-random" gives in a run in
    training placed on `devices`, as NumPy, and its loss."""
    import numpy as np

    import qewton
    from qewton.backends import use_backend
    from qewton.config.devices import DataParallel
    from qewton.optim.base import EvaluationPhase

    with use_backend(backend):
        graph, loss = _graphs(backend)["pinn-random"]()
        graph.seed(0)
        graph.setup()
        graph.to(devices[0] if len(devices) == 1 else DataParallel(devices))
        graph.run(EvaluationPhase.TRAIN)
        sampler = next(step.node for step in graph.plan.steps if isinstance(step.node, qewton.RandomUniformSampler))
        points = graph.value_of(sampler.output_ports[0])
        return np.asarray(backend.to_numpy(points)), float(backend.to_numpy(graph.value_of(loss)))


#: The optimizers a training runs with.
OPTIMIZERS = ("adam", "lbfgs")

#: How a training runs compiled (`GraphBasedTrainer(compile=...)`), by name.
COMPILATIONS = ("NONE", "REGIONS", "STEP")


def trained(backend, name: str, optimizer: str, devices: list, save_path: str, compile=False) -> tuple[list, dict]:
    """The parameter values of graph `name` after 3 steps of `optimizer`,
    trained placed on `devices` (one device: a training of its own) and
    compiled as `compile` (see `GraphBasedTrainer`), as
    NumPy, and the losses the trainer recorded last, by phase name and
    loss name."""
    import numpy as np

    from qewton.backends import use_backend
    from qewton.config.devices import DataParallel
    from qewton.optim import LBFGS, Adam, GraphBasedTrainer, OptimizationPhase

    backend.random.set_seed(0)
    with use_backend(backend):
        graph, loss = _graphs(backend)[name]()
        graph.seed(0)
        made = {"adam": Adam, "lbfgs": LBFGS}[optimizer]()
        phase = OptimizationPhase(optimizer=made, lr=0.01, max_iterations=3)
        placement = devices[0] if len(devices) == 1 else DataParallel(devices)
        trainer = GraphBasedTrainer(
            [phase], [graph], [loss.node], device=placement, save_path=save_path, enable_logging=False,
            compile=compile,
        )
        trainer.run(show_progress=False)
        values = [np.asarray(backend.to_numpy(value)) for value in trainer.trainable_parameters.values()]
        losses = {
            (phase.name, key): float(loss)
            for phase, recorded in trainer.train_state.detach_data(trainer.train_state.losses).items()
            for key, loss in recorded.items()
            if loss is not None
        }
        return values, losses


def all_trained(backend, devices: list, save_path: str) -> dict:
    """`trained` of every graph of `NAMES`, optimizer of `OPTIMIZERS` and
    compilation of `COMPILATIONS`, by (name, optimizer, compilation)."""
    from qewton.optim import Compilation

    return {
        (name, optimizer, compilation): trained(
            backend, name, optimizer, devices, f"{save_path}/{name}-{optimizer}-{compilation}",
            Compilation[compilation],
        )
        for name in NAMES
        for optimizer in OPTIMIZERS
        for compilation in COMPILATIONS
    }


def continued(backend, placements: list, save_path: str, reset: bool = False) -> tuple[list, int]:
    """The parameter values of fcn-data after a training on each of
    `placements` (lists of devices) in turn with one trainer, and its number
    of steps. It has a phase per kind of optimizer state: Adam (AMSGrad)
    with a schedule, SGD with momentum, L-BFGS; with `reset`, their
    optimizers start anew each time."""
    import numpy as np

    from qewton.backends import use_backend
    from qewton.config.devices import DataParallel
    from qewton.optim import LBFGS, SGD, Adam, GraphBasedTrainer, OptimizationPhase
    from qewton.optim.trainer.optimizers.schedulers import StepLR

    backend.random.set_seed(0)
    with use_backend(backend):
        graph, loss = _graphs(backend)["fcn-data"]()
        graph.seed(0)
        phases = [
            OptimizationPhase(Adam(), 0.01, 3, {"amsgrad": True}, StepLR(step_size=2, gamma=0.5)),
            OptimizationPhase(SGD(), 0.01, 3, {"momentum": 0.9}),
            OptimizationPhase(LBFGS(), 0.1, 2, {"max_iter": 3, "history_size": 3}),
        ]
        trainer = GraphBasedTrainer(phases, [graph], [loss.node], save_path=save_path, enable_logging=False, compile=False)
        for devices in placements:
            trainer.set_device(devices[0] if len(devices) == 1 else DataParallel(devices))
            if reset:
                trainer.reset_optimizers()
            trainer.run(show_progress=False)
        values = [np.asarray(backend.to_numpy(value)) for value in trainer.trainable_parameters.values()]
        return values, trainer.train_state.iteration


def warnings_of_training(backend, devices: list, save_path: str) -> list[str]:
    """The messages of the runtime warnings of a training of fcn-data with
    Adam, compiled as whole steps, placed on `devices`."""
    import warnings

    from qewton.optim import Compilation

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        trained(backend, "fcn-data", "adam", devices, save_path, Compilation.STEP)
    return [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


def failing_training(backend, devices: list, save_path: str, failure_name: str) -> None:
    """A training of fcn-data (8 steps) placed on `devices`, started by the
    trainer, in which rank 1 fails at the end of step 2 as the
    `failing_rank.Failure` named `failure_name`."""
    from failing_rank import Failure, FailsOnRank

    from qewton.backends import use_backend
    from qewton.config.devices import DataParallel
    from qewton.optim import Adam, GraphBasedTrainer, OptimizationPhase

    with use_backend(backend):
        graph, loss = _graphs(backend)["fcn-data"]()
        trainer = GraphBasedTrainer(
            [OptimizationPhase(optimizer=Adam(), lr=0.01, max_iterations=8)], [graph], [loss.node],
            callbacks=[FailsOnRank(Failure[failure_name])], device=DataParallel(devices), save_path=save_path,
            enable_logging=False,
        )
        trainer.run(show_progress=False)


def stop_after_training(backend, devices: list, save_path: str) -> float:
    """Seconds `stop` takes in a rank after a training of cnn-data compiled
    as whole steps, placed on `devices` (the trainer released)."""
    import time

    from qewton.optim import Compilation

    trained(backend, "cnn-data", "adam", devices, save_path, Compilation.STEP)
    start = time.monotonic()
    backend.parallel.stop()
    return time.monotonic() - start


def logged(backend, devices: list, save_path: str) -> dict:
    """The files a training of fcn-data with a CSV log (every step, 3
    steps), placed on `devices`, writes under `save_path`: relative path ->
    number of lines."""
    import os

    from qewton.backends import use_backend
    from qewton.config.devices import DataParallel
    from qewton.optim import Adam, CSVLogger, GraphBasedTrainer, OptimizationPhase

    backend.random.set_seed(0)
    with use_backend(backend):
        graph, loss = _graphs(backend)["fcn-data"]()
        graph.seed(0)
        phase = OptimizationPhase(optimizer=Adam(), lr=0.01, max_iterations=3)
        placement = devices[0] if len(devices) == 1 else DataParallel(devices)
        trainer = GraphBasedTrainer(
            [phase], [graph], [loss.node], callbacks=[CSVLogger()], device=placement,
            save_path=f"{save_path}/run", log_interval=1, compile=False,
        )
        trainer.run(show_progress=False)
    files = {}
    for directory, _, names in os.walk(save_path):
        for name in names:
            with open(os.path.join(directory, name)) as file:
                files[os.path.relpath(os.path.join(directory, name), save_path)] = len(file.readlines())
    return files


def measured(backend, devices: list, save_path: str) -> tuple[dict, dict]:
    """What the measuring callbacks write to `callback_info` in a training
    of cnn-data (8 steps), placed on `devices`, and the ranks in each table
    of their reports (None: rows without a column ``rank``; empty: no
    rows), by measurement name."""
    from qewton.analyzers.callbacks import MemoryCallback, MemorySplitCallback, TraceCallback, TrainingTimeCallback
    from qewton.backends import use_backend
    from qewton.config.devices import DataParallel
    from qewton.optim import Adam, GraphBasedTrainer, OptimizationPhase

    backend.random.set_seed(0)
    with use_backend(backend):
        graph, loss = _graphs(backend)["cnn-data"]()
        graph.seed(0)
        callbacks = [TrainingTimeCallback(window=3), MemoryCallback(), TraceCallback(units=2, skip=1), MemorySplitCallback()]
        trainer = GraphBasedTrainer(
            [OptimizationPhase(optimizer=Adam(), lr=0.01, max_iterations=8)], [graph], [loss.node],
            callbacks=list(callbacks), device=devices[0] if len(devices) == 1 else DataParallel(devices),
            save_path=save_path, enable_logging=False, compile=False,
        )
        trainer.run(show_progress=False)
        ranks = {
            name: None if rows and "rank" not in rows[0] else tuple(sorted({row["rank"] for row in rows}))
            for callback in callbacks
            for name, rows in callback.report.tables.items()
        }
        return dict(trainer.train_state.callback_info), ranks


def node_placements(backend, name: str, devices: list, one_by_one: bool) -> tuple:
    """Graph `name` placed over `devices`, as a whole or node by node: the
    placement and the device of every node, inside GraphNodes too, the part
    of its samples each source provides, and the training loss of a run."""
    import numpy as np

    from qewton.backends import use_backend
    from qewton.config.devices import DataParallel
    from qewton.data.dataloaders.base import DataNode
    from qewton.optim.base import EvaluationPhase
    from qewton.graphs.control_nodes.graph_node import nodes_inside

    placement = DataParallel(devices)
    with use_backend(backend):
        graph, loss = _graphs(backend)[name]()
        graph.seed(0)
        graph.setup()
        if one_by_one:
            for node in graph.nodes:
                node.to(placement)
        else:
            graph.to(placement)
        nodes = nodes_inside(graph.nodes)
        placements = [(node.name, node.placement, node.device) for node in nodes]
        parts = [node._part for node in nodes if isinstance(node, DataNode)]
        graph.run(EvaluationPhase.TRAIN)
        return placements, parts, float(np.asarray(backend.to_numpy(graph.value_of(loss))))
