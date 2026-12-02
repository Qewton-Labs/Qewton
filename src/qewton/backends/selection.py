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
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from qewton.backends.base import Backend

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
