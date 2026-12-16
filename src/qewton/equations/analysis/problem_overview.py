"""A summary of what a problem contains: coordinates, sets and
functions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from qewton.config.variables import Variable
from qewton.equations.model import infer_shapes
from qewton.equations.geometry import Shape, SetNode, coordinate_factors
from qewton.equations.expr import FunctionSymbol

if TYPE_CHECKING:
    from qewton.equations.model import Problem


@dataclass(frozen=True)
class Overview:
    """What a problem is made of. `print(overview(problem))` shows it.

    `time` is the time coordinate (a `TimeVariable`), if any, and `space` the other
    coordinates.
    `sets` lists every set, including the factors of products. `functions` maps each
    function to its output shape, and `assumed` holds those whose shape was not
    declared and was taken to be scalar.
    """

    time: Variable | None
    space: tuple[Variable, ...]
    sets: tuple[SetNode, ...]
    functions: dict[FunctionSymbol, Shape]
    assumed: frozenset[FunctionSymbol]
    constraints: int

    def __str__(self) -> str:
        lines = ["coordinates:"]
        for axis in self.space:
            lines.append(f"  {axis.name}  space, dim {axis.dim}")
        if self.time is not None:
            lines.append(f"  {self.time.name}  time")
        lines.append("sets:")
        lines += [f"  {node}  {node.describe()}" for node in self.sets]
        lines.append("functions:")
        for symbol, shape in self.functions.items():
            note = " (assumed)" if symbol in self.assumed else ""
            lines.append(f"  {_signature(symbol)}  {_describe_shape(shape)}{note}")
        lines.append(f"constraints: {self.constraints}")
        return "\n".join(lines)


def _signature(symbol: FunctionSymbol) -> str:
    if symbol.inputs is None:
        return f"{symbol.variable.name}  (constant)"
    axes = ", ".join(str(a.name) for a in coordinate_factors(symbol.inputs))
    return f"{symbol.variable.name}({axes})"


def _describe_shape(shape: Shape) -> str:
    if shape == ():
        return "scalar"
    if len(shape) == 1:
        return f"vector({shape[0]})"
    return f"tensor{shape}"


def overview(problem: Problem) -> Overview:
    """Collect the coordinates, sets and functions of a problem."""
    inference = infer_shapes(problem)
    time = problem.time
    space = tuple(
        sorted((a for a in problem.coordinates() if a != time), key=lambda a: str(a.name))
    )
    sets = sorted(problem.sets_with_factors(), key=lambda s: (s.codim, str(s)))
    functions = dict(sorted(inference.shapes.items(), key=lambda kv: str(kv[0])))
    return Overview(
        time,
        space,
        tuple(sets),
        functions,
        frozenset(inference.defaulted),
        len(problem.constraints),
    )
