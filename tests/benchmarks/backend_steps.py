"""Time per training step of Qewton against hand-written native code, per
backend (backends REQUIREMENTS R5, R19; T5).

Cases (sizes in `CASES`): `pinn` (FCN 3×64, Laplacian, 4096 new points
per step), `mlp` (FCN 6×1024, batch 4096), `fno` (FNO 2D, 64×64, batch
32), `deeponet` (128×3 branch and trunk, 256 functions × 64 points),
`pi-deeponet` (`deeponet` with tanh, physics-informed as the integrator
of `examples/Workshop/Solution_6.ipynb`: du/dx = f at the points and
50·u(0)² — data loading, a larger model and a derivative trained through),
`cnn` (5 convolutions 3×3, 64 channels, 64×64, batch 32), and
`mlp-host`: `mlp` with the data in host memory (R19: the DataLoader moves
the next batch while the step runs, so the step takes as long as on data
on the GPU), and `pinn-lbfgs`: `pinn` with L-BFGS instead of Adam, a fixed
number of updates per step (`native_steps.LBFGS`), and `pinn-ensemble`:
16 `pinn` models trained at once (`Vectorized`, R20; Qewton only, to
compare with 16 times `pinn`). The native steps are in
`native_steps.py`.

Variants per backend: Qewton (`GraphBasedTrainer`, Adam, the data in a
DataLoader), Qewton compiled by regions (`compile=Compilation.REGIONS`),
Qewton compiled (`compile=True`, `Compilation.STEP`), native, and for torch
native with `torch.compile` of the model and native as one CUDA graph. Each measurement runs in its own
process on one GPU and is taken by `qewton.analyzers` (Qewton: its
training callbacks, native: `analyze`): after `warmup` steps, the median
time per step of windows of `WINDOW` steps (waiting for the device at the
end of each), the peak device memory after the first step (MB, as the
backend's allocator counts it; data on the device included) and the
seconds of the windows that compiled. Float32 matrix products in full
precision unless `--tf32`.

    python tests/benchmarks/backend_steps.py                 # all, as a table
    python tests/benchmarks/backend_steps.py --cases pinn mlp --backends jax
"""

import argparse
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

#: name -> sizes; `native` and the Qewton builder take them as keywords.
CASES = {
    "pinn": {"n_points": 4096},
    "mlp": {"n_data": 16384, "batch": 4096},
    "mlp-host": {"n_data": 16384, "batch": 4096},
    "fno": {"n_data": 256, "batch": 32, "grid": 64},
    "deeponet": {"n_data": 4096, "batch": 256, "sensors": 64},
    "pi-deeponet": {"n_data": 4096, "batch": 256, "sensors": 64},
    "cnn": {"n_data": 256, "batch": 32, "grid": 64},
    "pinn-lbfgs": {"n_points": 4096},
    "pinn-ensemble": {"n_points": 4096, "members": 16},
}
BACKENDS = ["torch", "jax", "tensorflow"]
VARIANTS = ["qewton", "qewton-regions", "qewton-compiled", "native", "native-compiled", "native-graph"]
#: Steps per timed window: the analyzer waits for the device at its end.
WINDOW = 10


# region Qewton side


def _qewton_case(case: str, sizes: dict, backend, device):
    """(graph, constraint) of the case."""
    import numpy as np

    import qewton
    from qewton.geometries.continuous.domains_2d.rectangle import Rectangle

    rng = np.random.default_rng(0)
    on = qewton.cpu if case == "mlp-host" else device

    def tensor(shape):
        return backend.build_tensor(rng.normal(size=shape).astype(np.float32), qewton.Float32, on)

    def config(n, *axes):
        return qewton.DataConfiguration(qewton.BatchAxes(n), *axes)

    def supervised(model, data, inputs, target):
        constraint = qewton.MSEConstraint()
        graph = qewton.Graph()
        for port, model_input in zip(inputs, model.input_ports):
            graph.connect(port, model_input)
        graph.connect(model.output_ports[0], constraint.input_1)
        graph.connect(target, constraint.input_2)
        return graph, constraint

    if case in ("pinn", "pinn-lbfgs"):
        X, U = qewton.Variable("x", 2), qewton.Variable("u", 1)
        model = qewton.FCN(in_neurons=X, hidden_neurons=64, out_neurons=U, n_hidden_layers=3,
                           activation=qewton.bb.Tanh)

        def residual(u: U, x: X):  # type: ignore[valid-type]
            return u.laplacian(x) + 1.0

        sampler = qewton.RandomUniformSampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), n_points=sizes["n_points"])
        pipeline = qewton.PINNPipeline(sampler, [model], residual=residual)
        return pipeline, pipeline.constraint
    if case == "pinn-ensemble":
        from qewton.algorithms.building_blocks.vectorized import Vectorized
        from qewton.constraints import PINNConstraint

        X, U = qewton.Variable("x", 2), qewton.Variable("u", 1)
        model = qewton.FCN(in_neurons=X, hidden_neurons=64, out_neurons=U, n_hidden_layers=3,
                           activation=qewton.bb.Tanh)

        def member(x):
            return model(x).laplacian(x) + 1.0

        ensemble = Vectorized(qewton.FromFunctionNode(member, name="residual"), sizes["members"])
        constraint = PINNConstraint(ensemble)
        sampler = qewton.RandomUniformSampler(Rectangle(X, [0.0, 0.0], 1.0, 1.0), n_points=sizes["n_points"])
        graph = qewton.Graph()
        graph.connect(sampler.get_output_port(X), constraint.input_ports[0])
        return graph, constraint
    n, batch = sizes["n_data"], sizes["batch"]
    if case in ("mlp", "mlp-host"):
        X, U = qewton.Variable("x", 64), qewton.Variable("u", 1)
        data = qewton.DataLoader(qewton.ArrayLikeDataSet(
            [tensor((n, 64)), tensor((n, 1))],
            [config(n, qewton.FeatureAxes(X)), config(n, qewton.FeatureAxes(U))]), batch_size=batch)
        model = qewton.FCN(in_neurons=X, hidden_neurons=1024, out_neurons=U, n_hidden_layers=6,
                           activation=qewton.bb.ReLU)
        return supervised(model, data, [data.get_output_port(X)], data.get_output_port(U))
    if case in ("fno", "cnn"):
        channels, grid = (1 if case == "fno" else 3), sizes["grid"]
        axes = lambda: (qewton.FeatureAxes(shape=(channels,)), qewton.GeometryAxes(shape=(grid, grid)))  # noqa: E731
        data = qewton.DataLoader(qewton.ArrayLikeDataSet(
            [tensor((n, channels, grid, grid)), tensor((n, channels, grid, grid))],
            [config(n, *axes()), config(n, *axes())]), batch_size=batch)
        if case == "fno":
            model = qewton.FNO(n_modes=(16, 16), in_channels=1, out_channels=1, hidden_channels=32, n_layers=4,
                               positional_embedding=None, use_channel_mlp=False, lifting_channel_ratio=0)
        else:
            model = qewton.CNN(in_channels=3, hidden_channels=64, out_channels=3, n_hidden_layers=4,
                               kernel_size=(3, 3))
        return supervised(model, data, [data.output_ports[0]], data.output_ports[1])
    if case == "deeponet":
        sensors = sizes["sensors"]
        F, X, U = qewton.Variable("f", 1), qewton.Variable("x", 1), qewton.Variable("u", 1)
        points = np.linspace(0, 1, sensors, dtype=np.float32)[:, None]
        data = qewton.DataLoader(qewton.GridDataSet(
            data=[tensor((n, sensors, 1)), backend.build_tensor(np.broadcast_to(points, (n, sensors, 1)).copy(),
                                                                 qewton.Float32, on), tensor((n, sensors, 1))],
            feature_variables=[F, X, U], geometry_variable=X,
            point_grid=backend.build_tensor(points, qewton.Float32, on)), batch_size=batch)
        model = qewton.FCNDeepONet(trunk_input=X, branch_input=F, output=U, trunk_hidden_neurons=128,
                                   branch_hidden_neurons=128, trunk_hidden_layers=3, branch_hidden_layers=3,
                                   intermediate_neurons=64)
        constraint = qewton.MSEConstraint()
        graph = qewton.Graph()
        graph.connect(data.get_output_port(F), model.branch_port)
        graph.connect(data.get_output_port(X), model.trunk_port)
        graph.connect(model.output_ports[0], constraint.input_1)
        graph.connect(data.get_output_port(U), constraint.input_2)
        return graph, constraint
    if case == "pi-deeponet":
        # the integrator of examples/Workshop/Solution_6.ipynb: du/dx = f, u(0) = 0
        sensors = sizes["sensors"]
        F, X, U = (qewton.Variable(name, 1) for name in "fxu")
        points = np.linspace(0, 1, sensors, dtype=np.float32)[:, None]
        data = qewton.DataLoader(qewton.GridDataSet(
            data=[tensor((n, sensors, 1)), backend.build_tensor(np.broadcast_to(points, (n, sensors, 1)).copy(),
                                                                 qewton.Float32, on), tensor((n, sensors, 1))],
            feature_variables=[F, X, U], geometry_variable=X,
            point_grid=backend.build_tensor(points, qewton.Float32, on)), batch_size=batch)
        model = qewton.FCNDeepONet(trunk_input=X, branch_input=F, output=U, trunk_hidden_neurons=128,
                                   branch_hidden_neurons=128, trunk_hidden_layers=3, branch_hidden_layers=3,
                                   intermediate_neurons=64, activations=qewton.bb.Tanh)

        def ode_residual(x: X, f: F, u: U):  # type: ignore[valid-type]
            return u.gradient(x) - f

        def initial_residual(u: U):  # type: ignore[valid-type]
            return u[:, 0]

        ode = qewton.MSEConstraint(name="ode")
        initial = qewton.MSEConstraint(weight=50.0, name="initial")
        graph = qewton.Graph()
        with graph.tracker(0):
            f, x, _ = data()
            u = model(f, x)
            ode(ode_residual(x, f, u), 0.0)
            initial(initial_residual(u), 0.0)
        return graph, ode
    raise ValueError(f"Unknown case {case!r}.")


def qewton_trainer(case: str, backend_name: str, compiled, steps: int, callbacks: list, placement=None,
                   sizes: dict | None = None):
    """The Qewton training of a case: `steps` Adam (or L-BFGS) steps with
    `callbacks`, on `placement` (default the first GPU), with `sizes`
    (default those of `CASES`)."""
    import qewton
    from native_steps import LBFGS

    backend = qewton.backends.backend_named(backend_name)
    qewton.backends.set_seed(0)
    placement = qewton.cuda(0) if placement is None else placement
    with qewton.backends.use_backend(backend):
        graph, constraint = _qewton_case(case, sizes or CASES[case], backend, placement.local_device)
    if case.endswith("-lbfgs"):
        options = {key: value for key, value in LBFGS.items() if key != "lr"}
        phase = qewton.optim.OptimizationPhase(
            qewton.optim.LBFGS(backend=backend), LBFGS["lr"], steps,
            optimizer_args=options)
    else:
        phase = qewton.optim.OptimizationPhase(qewton.optim.Adam(backend=backend), 1e-3, steps)
    # validation only at step 0, before the measurement: native code does not validate
    return qewton.optim.GraphBasedTrainer([phase], [graph], [constraint], callbacks=callbacks, device=placement,
                                          enable_logging=False, compile=compiled, validation_interval=steps + 1,
                                          save_path=str(Path(os.environ.get("TMPDIR", "/tmp")) / "qewton_bench"))


# endregion


def _measure_qewton(case: str, backend_name: str, compiled, warmup: int, steps: int) -> dict:
    """Time per step (median of windows of `WINDOW` steps without compiling),
    peak memory (`PeakMemory` after the first step) and compile time of a
    Qewton training, measured by the analyzer's callbacks."""
    from qewton.analyzers import MemoryCallback, PeakMemory, ResourceReport, Timing, TrainingTimeCallback

    timing, memory = TrainingTimeCallback(window=WINDOW), MemoryCallback()
    qewton_trainer(case, backend_name, compiled, warmup + steps, [timing, memory]).run(show_progress=False)
    report = ResourceReport.joined([timing.report, memory.report])
    return _result(report.table(Timing), report.table(PeakMemory), backend_name)


def _measure_native(case: str, backend_name: str, compiled: bool, warmup: int, steps: int,
                    graphed: bool = False) -> dict:
    """As `_measure_qewton`, for the native step, measured by `analyze`."""
    import qewton
    from native_steps import BUILDERS

    from qewton.analyzers import PeakMemory, Timing, analyze

    # the backend's process settings (precision, memory growth) hold for native code too
    qewton.backends.backend_named(backend_name)
    options = {"graphed": True} if graphed else {}
    step, _ = BUILDERS[backend_name]()[case.removesuffix("-host")](**CASES[case], compiled=compiled, **options)
    report = analyze(step, [Timing(window=WINDOW), PeakMemory()], warmup=warmup, units=steps)
    return _result(report.table(Timing), report.table(PeakMemory), backend_name)


def _result(timing, peaks, backend_name: str) -> dict:
    """ms per step, MB at the peak (where the backend cannot reset its
    peak and it did not rise, the peak of the process, `since_start`),
    seconds of the compile windows."""
    measured = timing[~timing.compile]
    peak = peaks.peak_bytes.iloc[0]
    since_start = peak is None or peak != peak
    return {"ms": float(measured.seconds_per_unit.median()) * 1e3,
            "mb": (_process_peak_bytes(backend_name) if since_start else peak) / 2**20,
            "since_start": bool(since_start),
            "s": float((timing.seconds_per_unit * timing.units)[timing.compile].sum())}


def _process_peak_bytes(backend_name: str) -> float:
    """The peak device memory of this process so far, as the backend's
    allocator counts it."""
    if backend_name == "torch":
        import torch

        return torch.cuda.max_memory_allocated()
    if backend_name == "jax":
        import jax

        return jax.devices()[0].memory_stats()["peak_bytes_in_use"]
    import tensorflow as tf

    return tf.config.experimental.get_memory_info("GPU:0")["peak"]


def _measure(args) -> None:
    """In the child process: one measurement, printed as JSON."""
    import qewton

    if args.tf32:
        qewton.backends.set_float32_precision(qewton.backends.Float32Precision.TF32)
    compiled = args.variant.endswith("-compiled")
    try:
        if args.variant.startswith("qewton"):
            from qewton.optim import Compilation

            compilation = {"qewton": Compilation.NONE, "qewton-regions": Compilation.REGIONS,
                           "qewton-compiled": Compilation.STEP}[args.variant]
            result = _measure_qewton(args.case, args.backend, compilation, args.warmup, args.steps)
        else:
            result = _measure_native(args.case, args.backend, compiled, args.warmup, args.steps,
                                     graphed=args.variant == "native-graph")
        print(json.dumps(result))
    except NotImplementedError as error:
        print(json.dumps({"skipped": str(error)}))


def _applies(case: str, backend: str, variant: str) -> bool:
    if case == "pinn-ensemble":
        return variant.startswith("qewton")
    if variant in ("native-compiled", "native-graph"):
        return backend == "torch" and case != "mlp-host"
    return not (case == "mlp-host" and variant.startswith("native"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="*", default=list(CASES))
    parser.add_argument("--backends", nargs="*", default=BACKENDS)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--out", help="file to write the results to as JSON")
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--backend", help=argparse.SUPPRESS)
    parser.add_argument("--variant", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.variant:
        warnings.filterwarnings("ignore")
        _measure(args)
        return

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="8",
               PYTHONPATH=os.pathsep.join([str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]))
    results: dict = {}
    print(f"{'case':10} {'backend':11}" + "".join(f"{v:>17}" for v in VARIANTS) + "   (ms per step | peak MB)")
    for case in args.cases:
        for backend in args.backends:
            row = {}
            for variant in VARIANTS:
                if not _applies(case, backend, variant):
                    continue
                command = [sys.executable, __file__, "--case", case, "--backend", backend, "--variant", variant,
                           "--warmup", str(args.warmup), "--steps", str(args.steps)] + (["--tf32"] if args.tf32 else [])
                done = subprocess.run(command, capture_output=True, text=True, env=env)
                lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
                if done.returncode != 0 or not lines:
                    row[variant] = {"error": done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "?"}
                else:
                    row[variant] = json.loads(lines[-1])
            results[f"{case}/{backend}"] = row
            cells = []
            for variant in VARIANTS:
                value = row.get(variant)
                cells.append("-" if value is None
                             else f"{value['ms']:.2f} | {value['mb']:.0f}{'*' if value['since_start'] else ''}"
                             if "ms" in value
                             else "skipped" if "skipped" in value else "error")
            print(f"{case:10} {backend:11}" + "".join(f"{c:>17}" for c in cells), flush=True)
    print("* peak of the whole process (the backend cannot reset its peak and it did not rise after compiling)")
    print("windows with compiling (s):")
    for key, row in results.items():
        firsts = [f"{v} {row[v]['s']:.1f}" for v in VARIANTS if "s" in row.get(v, {})]
        if firsts:
            print(f"  {key:20} " + ", ".join(firsts))
    for key, row in results.items():
        for variant, value in row.items():
            if "error" in value:
                print(f"{key} {variant}: {value['error']}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
