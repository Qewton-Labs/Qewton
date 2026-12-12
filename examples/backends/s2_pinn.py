"""A PINN with derivatives up to second order, in any backend.

Solves the convection–diffusion equation with a mixed derivative

    -(Δu + ∂²u/∂x∂y) + β·∇u = f   on the unit square,   u = 0 on its boundary,

with β = (1, 0.5) and f such that u(x, y) = sin(πx) sin(πy). The residual
uses the Laplacian, the Hessian and the gradient of the network. The
backend is chosen once, by name (``torch``, ``jax`` or ``tensorflow``);
the rest of the script is the same for every backend.

    python examples/backends/s2_pinn.py --backend jax
"""

import argparse
import math

import numpy as np

import qewton
from qewton.geometries.continuous.domains_2d.rectangle import Rectangle

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--backend", default="torch", choices=["torch", "jax", "tensorflow"])
parser.add_argument("--iterations", type=int, default=3000, help="Adam steps; L-BFGS takes a tenth")
args = parser.parse_args()

# The one place where the backend is chosen.
backend = qewton.backends.backend_named(args.backend)
qewton.backends.set_backend(backend)
qewton.backends.set_seed(0)
device = qewton.cuda(0) if qewton.cuda(0) in backend.available_devices() else qewton.cpu

X = qewton.Variable("x", 2)
U = qewton.Variable("u", 1)
square = Rectangle(X, [0.0, 0.0], 1.0, 1.0)
BETA = (1.0, 0.5)

model = qewton.FCN(in_neurons=X, hidden_neurons=64, out_neurons=U, n_hidden_layers=3,
                   activation=qewton.bb.Tanh)


def source(x):
    """f of the exact solution sin(πx) sin(πy)."""
    sx, sy = qewton.bb.Sin()(math.pi * x[..., 0:1]), qewton.bb.Sin()(math.pi * x[..., 1:2])
    cx, cy = qewton.bb.Cos()(math.pi * x[..., 0:1]), qewton.bb.Cos()(math.pi * x[..., 1:2])
    return (2 * math.pi**2 * sx * sy - math.pi**2 * cx * cy
            + math.pi * (BETA[0] * cx * sy + BETA[1] * sx * cy))


def pde(u: U, x: X):  # type: ignore[valid-type]
    gradient = u.gradient(x)
    mixed = u.hessian(x)[..., 0, 1:2]
    convection = BETA[0] * gradient[..., 0:1] + BETA[1] * gradient[..., 1:2]
    return -(u.laplacian(x) + mixed) + convection - source(x)


def boundary(u: U):  # type: ignore[valid-type]
    return u


interior = qewton.PINNPipeline(qewton.RandomUniformSampler(square, n_points=4096), [model], residual=pde)
edge = qewton.PINNPipeline(qewton.RandomUniformSampler(square.boundary, n_points=1024), [model],
                           residual=boundary, weight=10.0)

trainer = qewton.optim.GraphBasedTrainer(
    optimization_phases=[
        qewton.optim.OptimizationPhase(optimizer=qewton.optim.Adam(), lr=1e-3,
                                       max_iterations=args.iterations),
        qewton.optim.OptimizationPhase(optimizer=qewton.optim.LBFGS(), lr=0.5,
                                       max_iterations=max(1, args.iterations // 10),
                                       optimizer_args={"line_search_fn": "strong_wolfe"}),
    ],
    graphs=[interior, edge],
    training_objectives=[interior.constraint, edge.constraint],
    device=device,
    enable_logging=False,
    compile=True,
)
trainer.run()

grid = np.stack(np.meshgrid(np.linspace(0, 1, 50), np.linspace(0, 1, 50)), -1).reshape(-1, 2)
exact = (np.sin(math.pi * grid[:, 0]) * np.sin(math.pi * grid[:, 1]))[:, None]
prediction = backend.to_numpy(model(backend.to(backend.build_tensor(grid, qewton.Float32), device)))
error = np.linalg.norm(prediction - exact) / np.linalg.norm(exact)
print(f"{args.backend}: relative L2 error {error:.2e}")
