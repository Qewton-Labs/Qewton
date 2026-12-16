from .base import Backend, TensorType, DeepLearningBackend, ComputingBackend
from .numpy.base import NumPyBackend
from .precision import Float32Precision
from .selection import (
    KNOWN_BACKENDS,
    backend_in_use,
    backend_of,
    backend_named,
    backend_or_in_use,
    common_backend,
    cpu_threads,
    deterministic,
    float32_precision,
    name_of,
    register_backend,
    registered_backends,
    resolve_backend,
    set_backend,
    set_cpu_threads,
    set_deterministic,
    set_float32_precision,
    set_seed,
    use_backend,
)

from .fem.base import FEMBackend
from .fem.mesh import MeshBackend
from .fem.function_space import FunctionSpaceBackend, FunctionSpaceType
from .fem.solve import SolveBackend
from .fem.form import FormBackend

# internal hierarchy: if torch exists, we set it as the default backend,
# otherwise if tensorflow exists, we set it as the default backend.
_backend_found = False

try:
    from .torch.base import TorchBackend

    DEFAULT_DL_BACKEND = TorchBackend
    _backend_found = True
except (ImportError, AttributeError):
    # Torch is not installed or failed to initialize (e.g. circular imports)
    pass

if not _backend_found:
    try:
        from .tensorflow.base import TensorflowBackend

        DEFAULT_DL_BACKEND = TensorflowBackend
        _backend_found = True
    except (ImportError, AttributeError):
        pass

if not _backend_found:
    DEFAULT_DL_BACKEND = DeepLearningBackend

set_backend(DEFAULT_DL_BACKEND)


# Optional FEM backends are imported on first use, so that importing
# qewton.backends needs none of their dependencies; a missing one raises an
# ImportError with an install hint when the backend is used.
_LAZY_BACKENDS = {"TensorMeshBackend": "qewton.backends.fem.tensormesh"}


def __getattr__(name: str):
    if name in _LAZY_BACKENDS:
        import importlib  # pylint: disable=import-outside-toplevel

        return getattr(importlib.import_module(_LAZY_BACKENDS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
