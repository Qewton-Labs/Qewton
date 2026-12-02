"""The backends the test suite runs over.

Every test that runs per backend takes them from here, so a new backend
enters every such test by its entry in `KNOWN`, and classes defined in
tests never do.

- `BACKENDS`, `DL_BACKENDS`: the installed backends (deep learning ones in
  the second list), as classes.
- `BACKEND_PARAMS`, `DL_BACKEND_PARAMS`: every known backend as a pytest
  parameter; one that cannot be imported (not installed or not written
  yet) is skipped with the reason.
"""

from __future__ import annotations

import importlib

import pytest

from qewton.backends.base import DeepLearningBackend

#: Every backend of Qewton as `module:Class`.
KNOWN = [
    "qewton.backends.numpy.base:NumPyBackend",
    "qewton.backends.torch.base:TorchBackend",
    "qewton.backends.tensorflow.base:TensorflowBackend",
    "qewton.backends.jax.base:JaxBackend",
]

#: Backends a deep learning test runs over although they are not installed.
DL_KNOWN = {"TorchBackend", "TensorflowBackend", "JaxBackend"}


def _load(path: str) -> tuple[str, type | None, str]:
    module, name = path.split(":")
    try:
        return name, getattr(importlib.import_module(module), name), ""
    except (ImportError, AttributeError) as error:
        return name, None, f"{path}: {error}"


_LOADED = [_load(path) for path in KNOWN]

BACKENDS = [backend for _, backend, _ in _LOADED if backend is not None]
DL_BACKENDS = [backend for backend in BACKENDS if issubclass(backend, DeepLearningBackend)]


def _param(name: str, backend: type | None, reason: str):
    if backend is None:
        return pytest.param(None, id=name, marks=pytest.mark.skip(reason=reason))
    return pytest.param(backend, id=name)


BACKEND_PARAMS = [_param(*loaded) for loaded in _LOADED]
DL_BACKEND_PARAMS = [
    _param(name, backend, reason)
    for name, backend, reason in _LOADED
    if (backend is not None and issubclass(backend, DeepLearningBackend))
    or (backend is None and name in DL_KNOWN)
]
