import logging
from collections.abc import Iterable

from .base import Backend, TensorType, DeepLearningBackend, ComputingBackend
from .numpy.base import NumPyBackend

from .fem.base import FEMBackend
from .fem.mesh import MeshBackend
from .fem.function_space import FunctionSpaceBackend, FunctionSpaceType
from .fem.solve import SolveBackend
from .fem.form import FormBackend

_LOG = logging.getLogger(__name__)

# internal hierarchy: if torch exists, we set it as the default backend,
# otherwise if tensorflow exists, we set it as the default backend.
_backend_found = False

BACKEND_DICT: dict[str, type[Backend]] = {
    "numpy": NumPyBackend,
}

try:
    from .torch.base import TorchBackend

    DEFAULT_DL_BACKEND = TorchBackend
    _backend_found = True
    BACKEND_DICT["torch"] = TorchBackend
except (ImportError, AttributeError):
    # Torch is not installed or failed to initialize (e.g. circular imports)
    pass

if not _backend_found:
    try:
        from .tensorflow.base import TensorflowBackend

        DEFAULT_DL_BACKEND = TensorflowBackend
        _backend_found = True
        BACKEND_DICT["tensorflow"] = TensorflowBackend
    except (ImportError, AttributeError):
        pass

if not _backend_found:
    DEFAULT_DL_BACKEND = DeepLearningBackend


def _concrete_backends(cls=ComputingBackend):
    """Recursively walks ComputingBackend's subclasses, yielding only the
    concrete ones (those that actually declare their own default_dtype -
    Backend.default_dtype is an unset ClassVar, so abstract intermediates
    like DeepLearningBackend never match)."""
    for sub in cls.__subclasses__():
        if "default_dtype" in vars(sub):
            yield sub
        yield from _concrete_backends(sub)


def resolve_backend(tensor) -> type[ComputingBackend]:
    """Finds the ComputingBackend subclass whose default_dtype matches the
    given tensor's type.

    Raises if no backend matches, or if more than one does. The latter can
    in principle happen if two backends wrap the same underlying tensor type
    (e.g. a hypothetical SciPy backend also using plain np.ndarray, same as
    NumPyBackend) - the tensor's type alone can't disambiguate that, so this
    fails loudly with both candidates named rather than silently guessing.
    Callers that already know their backend (e.g. via a Node/Geometry) should
    use it directly instead of inferring it from a tensor.
    """
    matches = [b for b in _concrete_backends() if isinstance(tensor, b.default_dtype)]
    if not matches:
        raise ValueError(
            f"No known backend recognizes tensors of type {type(tensor).__name__!r}."
        )
    if len(matches) > 1:
        names = ", ".join(b.__name__ for b in matches)
        raise ValueError(
            f"Ambiguous backend for tensor of type {type(tensor).__name__!r}: "
            f"{names} all declare it as their default_dtype. Pass the backend "
            "explicitly instead of inferring it from the tensor."
        )
    return matches[0]


def common_backend(
    backends: Iterable[type[ComputingBackend]] = (),
) -> type[ComputingBackend]:
    """The one backend all of `backends` are; NumPyBackend, the backend of plain
    numbers and of data spread over several backends, if there are none or several.
    Several backends are logged as a warning, as their data is converted."""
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


# Optional FEM backends are imported on first use, so that importing
# qewton.backends needs none of their dependencies; a missing one raises an
# ImportError with an install hint when the backend is used.
_LAZY_BACKENDS = {"TensorMeshBackend": "qewton.backends.fem.tensormesh"}


def __getattr__(name: str):
    if name in _LAZY_BACKENDS:
        import importlib  # pylint: disable=import-outside-toplevel

        return getattr(importlib.import_module(_LAZY_BACKENDS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
