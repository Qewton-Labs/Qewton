"""Checks for plain numbers, shared by expressions, sets and tasks.

Python and numpy numbers count; bools do not, although Python treats them as ints.
"""

from __future__ import annotations

from numbers import Integral, Real


def is_real(value: object) -> bool:
    """Whether `value` is a real number: an int or float of Python or numpy."""
    return isinstance(value, Real) and not isinstance(value, bool)


def is_integer(value: object) -> bool:
    """Whether `value` is an integer: an int of Python or numpy."""
    return isinstance(value, Integral) and not isinstance(value, bool)


def plain(value: Real) -> int | float:
    """A real number as a Python int or float, e.g. for numpy scalars."""
    return int(value) if is_integer(value) else float(value)
