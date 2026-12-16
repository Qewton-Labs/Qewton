"""The notation expressions are printed in: how tightly a node binds as an operand
(`Precedence`), and how numbers are written."""

from __future__ import annotations

from enum import IntEnum

_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


class Precedence(IntEnum):
    """How tightly an expression binds as an operand, loosest first: an operand
    that binds looser than its operator needs is put in parentheses, as in
    (u + v)·w."""

    SUM = 1
    PRODUCT = 2
    PREFIX = 3
    POWER = 4
    ATOM = 5


def number_text(value: float | tuple) -> str:
    """A number, or nested tuples of numbers as a vector (…) or a matrix […].

    Args:
        value: A float or nested tuples of floats.

    Returns:
        str: The text, e.g. "2", "0.5", "(1, 0)" or "[(1, 0), (0, 1)]".
    """
    if not isinstance(value, tuple):
        return f"{value:g}"
    inner = ", ".join(number_text(item) for item in value)
    return f"[{inner}]" if value and isinstance(value[0], tuple) else f"({inner})"


def superscript(value: float) -> str | None:
    """A non-negative whole number as a superscript, e.g. "²" for 2.

    Args:
        value: A number.

    Returns:
        str or None: The superscript; None for a negative or fractional number.
    """
    if value < 0 or not float(value).is_integer():
        return None
    return str(int(value)).translate(_SUPERSCRIPT)


def subscript(text: str) -> str:
    """`text` as a subscript: "_x" for one character, "_{x_1}" for more.

    Args:
        text: The text.

    Returns:
        str: The subscript.
    """
    return f"_{text}" if len(text) == 1 else f"_{{{text}}}"
