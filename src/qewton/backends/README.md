# Backends

Qewton computes with PyTorch, TensorFlow or JAX as deep learning backend,
and with NumPy on the host. A model, its data pipeline and its trainer are
written once; the backend is chosen in one place. Nodes are written
against the backend API (`backend.math`, `backend.nn`, ...), never against
a library directly. Requirements and measurements are in
[REQUIREMENTS.md](REQUIREMENTS.md), the reasons for the design in
[DECISIONS.md](DECISIONS.md).

## Choosing the backend

```python
import qewton

backend = qewton.backends.backend_named("jax")   # "torch", "tensorflow", "jax", "numpy"
qewton.backends.set_backend(backend)              # everything created without a backend uses it
qewton.backends.set_seed(0)
device = qewton.cuda(0) if qewton.cuda(0) in backend.available_devices() else qewton.cpu
```

`use_backend(backend)` is the same as a context. Objects take the backend
of their source where they have one (a sampler from its geometry, a data
loader from its dataset); giving another one explicitly raises. Mixing two
deep learning backends in one graph fails when connecting
(`DataConfigMismatchError`). Qewton imports only the default backend's
library (torch if installed); `backend_named` imports the others when
asked. `examples/backends` holds a data fit, a PINN and operator learning
that run in every backend (`--backend`).

## The backend API

A backend consists of parts, each implementing a protocol:

| Part | What it provides |
|---|---|
| `math` | NumPy-like operations, including `vmap` (a function of one member over a leading member axis) |
| `linalg` | linear algebra |
| `random` | random numbers, keys (`key`, `split`, `fold_in`, `keyed`) |
| `transfer` | copying values to a device while other work runs |
| `profile` | waiting, memory and environment for `qewton.analyzers` |
| `nn` | layers' operations (`linear`, convolutions, ...) |
| `grad` | derivatives (`vjp`, `jvp`, `custom_vjp`, `constant`) and the differential operators |
| `param` | parameter tensors |
| `optim` | optimizers, schedulers and compiled training steps |
| `parallel` | the ranks of a run over several devices: `rank`, `world`, collectives |

Operations follow NumPy's semantics. Float32 is the default dtype; float64
on request (JAX switches x64 on).

## Settings for every backend

```python
qewton.backends.set_float32_precision(qewton.backends.Float32Precision.TF32)  # default: FULL
qewton.backends.set_deterministic(True)   # default: False (faster algorithms)
qewton.backends.set_seed(0, portable=True)
qewton.backends.set_cpu_threads(4)        # default: the library's (one per core)
```

Each applies to every backend, also to those imported later.
Determinism, with a seed, repeats a training bit for bit on one machine.
CPU threads: few suit trainings on a GPU and shared machines, many large
computations on the CPU. torch takes the setting at any time, TensorFlow
only before its first computation; JAX has no setting (limit the
process's cores, e.g. `taskset`), NumPy's operations use one thread and
its BLAS the environment's (`OMP_NUM_THREADS`).
Portable mode draws the same random numbers in every backend (slower;
binomial, Poisson, gamma and beta numbers are not available in it).

Several backends coexist in one process in any import order; TF and JAX
take GPU memory as they need it unless configured otherwise.

## Moving to another device or backend

```python
graph.to(backend=qewton.backends.backend_named("jax"))   # every node, inside GraphNodes too
graph.to(cuda(1))                                        # its device (or a DataParallel placement)
trainer.run()                                            # goes on where it stopped, in JAX
```

`to(device=None, backend=None)` of nodes, graphs, geometries, data sets
and meshes moves to a device, a backend or both; None keeps each. It
changes the objects themselves: the data they hold becomes data of the
backend, on the device. A node records its placement (`Node.placement`, and
its device in this process, `Node.device`; not saved); a node without inputs computes on it. What moves is what the
classes mark with `BackendData` where they declare their attributes:

```python
class StateNode(Node[TensorType]):
    initial_value: BackendData[TensorType]
    _value: BackendData[TensorType]
```

A marked attribute may hold tensors, containers of them and objects that
move themselves (nodes, graphs, geometries, data sets). A tensor stays on
its device and the moved one shares its memory (DLPack), unless the new
backend cannot compute there (NumPy and a GPU): a tensor of the old backend
still held elsewhere changes with it when written in place. Parameters are
copied. A tensor of the old
backend, or not on the device moved to, left in an attribute not marked
raises, naming it; a class with data a mark cannot reach extends
`_moved_with`. `memory_consumption` counts the marked tensors, each once.
A node moved alone to another backend no longer
matches neighbors of the old backend: the graph raises a
`DataConfigMismatchError` at its next run, unless the edges between them
convert (`connect(..., convert=True)`). A graph holding nodes of several backends moves only those of
`from_backend`.

An optimizer computes with the backend of its parameters. A second
`trainer.run()` continues the optimizers (moments, L-BFGS history,
schedules), also after the graphs moved to another backend;
`trainer.reset_optimizers()` starts them anew. A phase whose parameters
are of several backends raises when it starts.

## Derivatives

Differential operators (`gradient`, `laplacian`, `hessian`, ...) take
`differentiation`, a `DifferentiationMode` (`REVERSE`, `FORWARD`,
`REVERSE_OVER_REVERSE`, `FORWARD_OVER_REVERSE`) or `AUTO`, the faster mode
of the backend for the sizes at hand. Computations in NumPy (SciPy, FEM
packages) are nodes of the NumPy backend in graphs of every backend, see the
graphs README; a node gives a derivative rule of its own by `vjp`
(`CustomDerivative`), in NumPy or in backend operations.

## Compiled training

`GraphBasedTrainer(compile=...)` takes a `Compilation` (`qewton.optim`),
the same in every backend:

| `compile` | A training step | Compiling |
|---|---|---|
| `Compilation.STEP`, `True` (default) | one program: losses with their derivatives, gradient, update. JAX `jax.jit`, TF XLA, torch `torch.compile` of the gradient (by `torch.func`) recorded with the update as a CUDA graph | JAX, TF 1–5 s; torch longer (6–17 s in the benchmark cases), the longer the larger the graph |
| `Compilation.REGIONS` | the regions of traceable nodes compiled one by one, gradient and update around them; torch on a GPU records the step as a CUDA graph | short |
| `Compilation.NONE`, `False` | eagerly | – |

On the CPU torch runs `STEP` and `REGIONS` eagerly. A step that cannot run
as `STEP` (a node is not traceable, of a second backend, or the compiler
fails on it, e.g. torch on `Vectorized`) runs as `REGIONS`, with a warning
naming the reason. `STEP` gives the fastest steps where many small
operations or derivatives with respect to values make up a step (PINNs,
operator networks); steps of large matrix products or convolutions run
about as fast with `REGIONS`, which compiles faster.
`graph.run(compiled=True)` compiles the traceable regions of a single
run.

## Several devices

A training runs over several devices with a placement as the trainer's
device; every device is a process of its own, a *rank*:

```python
from qewton.config.devices import DataParallel

trainer = GraphBasedTrainer(phases, graphs, objectives, device=DataParallel([cuda(0), cuda(1)]))
trainer.run()   # from a script, a notebook or an application
```

`run` starts the ranks and afterwards holds the result of rank 0, as
after a training on one device (optim README). A cluster job starts one
process per GPU with its launcher (`torchrun`, `srun`, `mpirun`); every
process runs the same script and calls `qewton.backends.parallel.start(backend)`
first, rank and world come from the launcher's environment. Any function
runs on ranks with `run_on_ranks(function, devices, backend, args)`, which
returns what each rank returns and raises the error of a failing rank.
Functions defined in a notebook reach the ranks with `cloudpickle`
installed (extra `parallel`).

Every backend communicates with its own library (NCCL on GPUs, gloo or
rings on CPUs). TensorFlow compiles a step over several ranks without XLA.
In JAX, a training batch that does not divide by the number of ranks
makes its steps run eagerly, with a warning. Where NCCL does not use the
direct connections between GPUs on different PCIe switches or sockets
by itself, `NCCL_P2P_LEVEL=SYS` lets it (on a machine with 4 RTX A6000 on
two sockets, an `all_reduce` of 4.5 MB on 4 GPUs took 9.7 ms without and
0.5 ms with it).

## Unsupported operations

Calling an operation a backend lacks raises `ValueError` naming backend
and operation. The list (checked against `backend.unsupported_ops()` by
the tests):

<!-- unsupported-ops -->
| Backend | Unsupported |
|---|---|
| NumPy | – |
| torch | `math.bartlett`, `math.blackman`, `math.correlate`, `math.hamming`, `math.hanning`, `math.histogram`, `math.kaiser`, `math.vectorize` |
| TensorFlow | `math.bartlett`, `math.blackman`, `math.correlate`, `math.hamming`, `math.hanning`, `math.kaiser`, `math.vectorize` |
| JAX | – |
<!-- /unsupported-ops -->

## Benchmarks

`tests/benchmarks/backend_steps.py` measures the time and peak memory per
training step of Qewton against native code in each backend (not part of
the test run):

```
python tests/benchmarks/backend_steps.py --cases pinn mlp --backends jax --gpu 0
```

`tests/benchmarks/parallel_steps.py` measures the time per step on 1, 2
and 4 GPUs at the same global batch:

```
python tests/benchmarks/parallel_steps.py --cases fno --backends torch --gpus 1 2 4
```
