"""Known functions at fixed points, and the evaluation of a residual at them through
the constraint a PINN trains on.

The functions: u = x_1² x_2 and v = (x_1², x_1 x_2) on Omega in x, w = (y_2², y_3²,
y_1²) in y, and q = t² x_1 in x and t.
"""

# pylint: disable=invalid-name  # names mirror the notation: Omega, Gamma, I
from __future__ import annotations

import torch

from qewton.config.variables import TimeVariable, Variable
from qewton.constraints import PINNConstraint
from qewton.problems.equations import Boundary, Domain, FunctionSymbol
from qewton.problems.formulations import Residual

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


def evaluate(residual: Residual, at: dict[str, torch.Tensor]) -> torch.Tensor:
    """The residual at the points of `at`, through the residual node of
    `PINNConstraint(residual)`."""
    node = PINNConstraint(residual).residual_node
    return node(*(at[port.name] for port in node.input_ports)).detach()
