"""The optional dependencies of the TensorMesh backend, checked when it is imported.

The backend needs PyTorch and the ``tensormesh-fem`` distribution, which provides the
module ``tensormesh`` and brings torch-sla, the sparse solvers. An unrelated PyPI
distribution, ``tensormesh`` (an API client), installs a module of the same name; with
it, ``import tensormesh`` succeeds but has no FEM library, so the module is checked
for what the backend uses.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util

DISTRIBUTION = "tensormesh-fem"
SUPPORTED = ((0, 3), (0, 4))  # versions from 0.3 up to, not including, 0.4
_HINT = 'Install it with `pip install "qewton[tensormesh]"`.'


def _distributions_providing(module: str) -> list[str]:
    return sorted(set(importlib.metadata.packages_distributions().get(module, [])))


def _version(text: str) -> tuple[int, ...]:
    parts = []
    for part in text.split(".")[:2]:
        digits = "".join(c for c in part if c.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


def _load_torch():
    try:
        return importlib.import_module("torch")
    except ImportError as error:
        raise ImportError(
            f"The TensorMesh FEM backend requires PyTorch. {_HINT}"
        ) from error


def _load_tensormesh():
    if importlib.util.find_spec("tensormesh") is None:
        raise ImportError(
            f"The TensorMesh FEM backend requires the '{DISTRIBUTION}' package. {_HINT}"
        )
    module = importlib.import_module("tensormesh")
    if not all(hasattr(module, name) for name in ("Mesh", "Condenser", "element")):
        others = [d for d in _distributions_providing("tensormesh") if d != DISTRIBUTION]
        culprit = f" (installed by {', '.join(others)})" if others else ""
        raise ImportError(
            f"The installed module 'tensormesh'{culprit} is not the FEM library "
            f"'{DISTRIBUTION}': both use the same module name. Uninstall the other "
            f"package, then install '{DISTRIBUTION}'. {_HINT}"
        )
    try:
        version = importlib.metadata.version(DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return module  # a source checkout without metadata: trust the module
    low, high = SUPPORTED
    if not low <= _version(version) < high:
        raise ImportError(
            f"The TensorMesh FEM backend supports '{DISTRIBUTION}' "
            f"{'.'.join(map(str, low))} up to {'.'.join(map(str, high))} (exclusive), "
            f"found {version}. {_HINT}"
        )
    return module


def _load_solver_backends():
    try:
        from torch_sla import backends  # pylint: disable=import-outside-toplevel
    except ImportError as error:
        raise ImportError(
            f"The TensorMesh FEM backend requires torch-sla, a dependency of "
            f"'{DISTRIBUTION}'. {_HINT}"
        ) from error
    return backends


torch = _load_torch()
tensormesh = _load_tensormesh()
sla_backends = _load_solver_backends()
