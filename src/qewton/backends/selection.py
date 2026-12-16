"""The backend in use: the one nodes, geometries and optimizers get when
they are created without a backend.

```python
import qewton
from qewton.backends.jax.base import JaxBackend

qewton.backends.set_backend(JaxBackend)       # for the whole script

with qewton.backends.use_backend(JaxBackend):  # for what is created inside
    model = FCN(...)
```

Initially it is `DEFAULT_DL_BACKEND` (torch if installed), set when
`qewton.backends` is imported.

Settings of the libraries that hold for the whole process, like the
precision of float32 matrix products, are set here for every backend:

```python
qewton.backends.set_float32_precision(Float32Precision.TF32)
qewton.backends.set_deterministic(True)
```

Every backend of Qewton has a name (`KNOWN_BACKENDS`), under which its
tensors are saved; a backend is imported when it is first needed, e.g. to
load a file saved with it.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from qewton.backends.base import Backend, ComputingBackend
from qewton.backends.precision import Float32Precision

_LOG = logging.getLogger(__name__)
_default: type[Backend] = Backend
_in_context: ContextVar[type[Backend] | None] = ContextVar("backend_in_use", default=None)


def set_backend(backend: type[Backend]) -> None:
    """Uses `backend` wherever no backend is given and no `use_backend`
    context is active."""
    global _default
    _default = backend


@contextmanager
def use_backend(backend: type[Backend]) -> Iterator[type[Backend]]:
    """Uses `backend` for everything created inside the context without a
    backend; contexts can be nested."""
    token = _in_context.set(backend)
    try:
        yield backend
    finally:
        _in_context.reset(token)


def backend_in_use() -> type[Backend]:
    """The backend of the innermost `use_backend` context, else the one of
    `set_backend`."""
    in_context = _in_context.get()
    return _default if in_context is None else in_context


def backend_or_in_use(backend: type[Backend] | None) -> type[Backend]:
    """`backend` if given, else the backend in use."""
    return backend_in_use() if backend is None else backend


_registered: list[type[ComputingBackend]] = []
_float32_precision = Float32Precision.FULL
#: The seed of `set_seed` (None until set) and whether it is portable.
_seed: int | None = None
_portable = False
_deterministic = False
#: The CPU threads of `set_cpu_threads`; None: each library's default.
_cpu_threads: int | None = None


def register_backend(backend: type[ComputingBackend]) -> None:
    """Applies the process-wide settings to `backend`, now and whenever they
    change. Every backend module calls it once its backend is defined."""
    if backend not in _registered:
        _registered.append(backend)
    backend.apply_float32_precision(_float32_precision)
    backend.apply_determinism(_deterministic)
    if _cpu_threads is not None:
        backend.apply_cpu_threads(_cpu_threads)
    if _seed is not None:
        _seed_backend(backend)


def set_seed(seed: int, portable: bool = False) -> None:
    """Seeds the random numbers of every backend (also of those imported
    later).

    Args:
        seed: The seed of each backend's global generator.
        portable: Whether every backend draws the same numbers for the same
            seed (`PortableRandom`): slower, meant for comparing backends.
            False (default) leaves each backend its own generator.
    """
    global _seed, _portable
    _seed, _portable = seed, portable
    for backend in _registered:
        _seed_backend(backend)


def _seed_backend(backend: type[ComputingBackend]) -> None:
    from qewton.backends.portable_random import PortableRandom

    backend.random.portable = PortableRandom(backend, _seed) if _portable else None
    backend.random.set_seed(_seed)


#: Every backend of Qewton by name, as `module:Class`.
KNOWN_BACKENDS: dict[str, str] = {
    "numpy": "qewton.backends.numpy.base:NumPyBackend",
    "torch": "qewton.backends.torch.base:TorchBackend",
    "tensorflow": "qewton.backends.tensorflow.base:TensorflowBackend",
    "jax": "qewton.backends.jax.base:JaxBackend",
}


def backend_named(name: str) -> type[ComputingBackend]:
    """The backend of `name` in `KNOWN_BACKENDS`, imported if it is not yet.

    Raises:
        ImportError: If its library is not installed.
    """
    module, cls = KNOWN_BACKENDS[name].split(":")
    return getattr(importlib.import_module(module), cls)


def name_of(backend: type[ComputingBackend]) -> str:
    """The name of `backend` in `KNOWN_BACKENDS`."""
    path = f"{backend.__module__}:{backend.__qualname__}"
    for name, known in KNOWN_BACKENDS.items():
        if known == path:
            return name
    raise ValueError(f"{backend.__name__} is no backend of Qewton.")


def registered_backends() -> list[type[ComputingBackend]]:
    """The backends imported so far, in the order they were registered."""
    return list(_registered)


def backend_of(value: Any) -> type[ComputingBackend] | None:
    """The imported backend whose tensors `value` is one of, else None."""
    for backend in _registered:
        if isinstance(value, backend.default_dtype):
            return backend
    return None


def resolve_backend(value: Any) -> type[ComputingBackend]:
    """The imported backend whose tensors `value` is one of. Callers that
    know their backend (e.g. of a node or geometry) use it instead.

    Raises:
        ValueError: If `value` is a tensor of no imported backend.
    """
    backend = backend_of(value)
    if backend is None:
        raise ValueError(f"No known backend recognizes tensors of type {type(value).__name__!r}.")
    return backend


def common_backend(
    backends: Iterable[type[ComputingBackend]] = (),
) -> type[ComputingBackend]:
    """The one backend all of `backends` are; NumPyBackend, the backend of plain
    numbers and of data spread over several backends, if there are none or several.
    Several backends are logged as a warning, as their data is converted."""
    from qewton.backends.numpy.base import NumPyBackend  # imported late: it registers itself here

    found = set(backends)
    if len(found) == 1:
        return found.pop()
    if found:
        names = ", ".join(sorted(backend.__name__ for backend in found))
        _LOG.warning(
            "The data uses several backends (%s); it is computed with %s.",
            names,
            NumPyBackend.__name__,
        )
    return NumPyBackend


def set_float32_precision(precision: Float32Precision) -> None:
    """Computes float32 matrix products and convolutions of every backend in
    `precision`; `Float32Precision.FULL` until set."""
    global _float32_precision
    _float32_precision = precision
    for backend in _registered:
        backend.apply_float32_precision(precision)


def float32_precision() -> Float32Precision:
    """The precision of float32 matrix products and convolutions."""
    return _float32_precision


def set_cpu_threads(threads: int) -> None:
    """Lets every backend (also those imported later) compute on the CPU
    with `threads` threads. Until set, each library uses its own default,
    one thread per core.

    Few threads suit trainings on the GPU, whose CPU work (gathering and
    copying batches) consists of small operations, and machines shared with
    other processes; computations of large tensors on the CPU need many.
    Some libraries take the setting only before their first computation: set
    it at the start of the program; a backend warns if it is too late.

    Args:
        threads: The number of threads, at least 1.

    Raises:
        ValueError: If `threads` is less than 1.
    """
    if threads < 1:
        raise ValueError(f"Computing needs at least one thread, not {threads}.")
    global _cpu_threads
    _cpu_threads = threads
    for backend in _registered:
        backend.apply_cpu_threads(threads)


def cpu_threads() -> int | None:
    """The CPU threads of :func:`set_cpu_threads`; None: each library's
    default."""
    return _cpu_threads


def set_deterministic(deterministic: bool = True) -> None:
    """Makes every backend (also those imported later) compute the same
    results from the same inputs, or lets it choose faster algorithms that
    may differ in rounding (default). Together with the seed and the steps
    of runs (`Graph.run`), a training is then repeated bit for bit on the
    same machine and versions.

    Deterministic algorithms are slower; an operation without one raises
    (torch, TensorFlow). Some libraries read the setting when they start
    computing on the GPU: set it at the start of the program, before the
    first computation; a backend warns if it is too late.

    Args:
        deterministic: Whether every backend computes deterministically.
    """
    global _deterministic
    _deterministic = deterministic
    for backend in _registered:
        backend.apply_determinism(deterministic)


def deterministic() -> bool:
    """Whether every backend computes deterministically
    (:func:`set_deterministic`)."""
    return _deterministic
