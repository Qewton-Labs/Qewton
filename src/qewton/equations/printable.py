"""Mixin that gives symbolic objects a readable str() and notebook display.

The printer lives in printing/text.py, which sets `printer` on import. This module imports
nothing, so the symbolic classes can use it without an import cycle.
"""

from __future__ import annotations

from collections.abc import Callable


class Printable:
    """Mixin: `str()` and the notebook display go through `printer`.

    `printer` is `pretty`, installed when `qewton.equations.printing` is imported
    (which `import qewton.equations` does); before that, `str()` is the default
    object text.
    """

    printer: Callable[[object], str] | None = None

    def __str__(self) -> str:
        printer = self.printer
        return object.__str__(self) if printer is None else printer(self)

    def _ipython_display_(self):
        # IPython's dataclass printer would otherwise win over _repr_pretty_.
        from IPython.display import display  # only called inside IPython

        display({"text/plain": str(self)}, raw=True)
