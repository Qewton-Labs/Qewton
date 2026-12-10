"""The errors raised when an expression is built from parts that do not fit."""

from __future__ import annotations


class ShapeError(ValueError):
    """The shapes of the operands of a node do not fit, e.g. the divergence of a
    scalar or the sum of a vector and a matrix."""


class AxisError(ValueError):
    """An expression uses coordinates inconsistently, e.g. a derivative along a
    coordinate its operand does not depend on."""
