"""Known functions at fixed points, and the evaluation of a residual at them through
the constraint a PINN trains on.

The functions: u = x_1² x_2 and v = (x_1², x_1 x_2) on Omega in x, w = (y_2², y_3²,
y_1²) in y, and q = t² x_1 in x and t. An evaluation computes them from the
coordinates in the graph of the residual, as the models of a PINN do, so that its
derivatives go through them.
"""

# pylint: disable=invalid-name  # names mirror the notation: Omega, Gamma, I
from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

import torch

from qewton.algorithms.building_blocks.array_operations import ConcatNode
from qewton.config.variables import TimeVariable, Variable
from qewton.constraints import PINNConstraint
from qewton.graphs.control_nodes.graph_node import FromFunctionNode
from qewton.problems.equations import Boundary, Domain, FunctionSymbol

x, y, t = Variable("x", dim=2), Variable("y", dim=3), TimeVariable()
Omega, Space, I = (
    Domain("Omega", ambient=x),
    Domain("Space", ambient=y),
    Domain("I", ambient=t),
)
Gamma = Boundary(Omega)

u = FunctionSymbol(Variable("u", dim=1), x)
v = FunctionSymbol(Variable("v", dim=2), x)
w = FunctionSymbol(Variable("w", dim=3), y)
q = FunctionSymbol(Variable("q", dim=1), x * t)

N = 8
NORMAL = (0.6, 0.8)


def values() -> dict[str, torch.Tensor]:
    """The coordinates at N fixed points, tracked for gradients, and the known
    functions and a constant normal there, by input name."""
    generator = torch.Generator().manual_seed(0)
    X = torch.rand(N, 2, generator=generator).requires_grad_()
    Y = torch.rand(N, 3, generator=generator).requires_grad_()
    T = torch.rand(N, 1, generator=generator).requires_grad_()
    x1, x2 = X[:, :1], X[:, 1:]
    y1, y2, y3 = Y[:, :1], Y[:, 1:2], Y[:, 2:]
    return {
        "x": X,
        "y": Y,
        "t": T,
        "u": x1**2 * x2,
        "v": torch.cat([x1**2, x1 * x2], dim=1),
        "w": torch.cat([y2**2, y3**2, y1**2], dim=1),
        "q": T**2 * x1,
        "normals": torch.tensor([NORMAL]).repeat(N, 1),
    }


# A known function: the coordinates it depends on, and how a graph computes it from
# them.
Field = tuple[tuple[str, ...], Callable[..., Any]]

FIELDS: dict[str, Field] = {
    "u": (("x",), lambda x: x[..., 0:1] ** 2 * x[..., 1:2]),
    "v": (("x",), lambda x: ConcatNode(-1)(x[..., 0:1] ** 2, x[..., 0:1] * x[..., 1:2])),
    "w": (
        ("y",),
        lambda y: ConcatNode(-1, 3)(y[..., 1:2] ** 2, y[..., 2:3] ** 2, y[..., 0:1] ** 2),
    ),
    "q": (("x", "t"), lambda x, t: t**2 * x[..., 0:1]),
}


def evaluate(
    residual: Callable, at: dict[str, torch.Tensor], fields: Mapping[str, Field] = FIELDS
) -> torch.Tensor:
    """The residual at the points of `at`, through the residual node of
    `PINNConstraint(residual)`: its functions computed by `fields` in the same graph,
    its coordinates and normals taken from `at`."""
    node = PINNConstraint(residual).residual_node
    names = [port.name for port in node.input_ports]
    needed = [c for n in names if n in fields for c in fields[n][0]]
    given = list(dict.fromkeys(needed + [n for n in names if n not in fields]))

    def traced(*inputs):
        known = dict(zip(given, inputs))
        for name in names:
            if name in fields:
                coordinates, compute = fields[name]
                known[name] = compute(*(known[c] for c in coordinates))
        return node(*(known[n] for n in names))

    parameter = inspect.Parameter.POSITIONAL_OR_KEYWORD
    traced.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [inspect.Parameter(n, parameter) for n in given]
    )
    return FromFunctionNode(traced)(*(at[n] for n in given)).detach()
