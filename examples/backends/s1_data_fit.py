"""Fit a function to data with a fully connected network, in any backend.

The backend is chosen once, by name (``torch``, ``jax`` or
``tensorflow``); the rest of the script is the same for every backend.
The data is made with NumPy and turned into tensors of the chosen backend.

    python examples/backends/s1_data_fit.py --backend jax
"""

import argparse

import numpy as np

import qewton

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--backend", default="torch", choices=["torch", "jax", "tensorflow"])
parser.add_argument("--iterations", type=int, default=2000, help="Adam steps; L-BFGS takes a tenth")
args = parser.parse_args()

# The one place where the backend is chosen.
backend = qewton.backends.backend_named(args.backend)
qewton.backends.set_backend(backend)
qewton.backends.set_seed(0)
device = qewton.cuda(0) if qewton.cuda(0) in backend.available_devices() else qewton.cpu

# Data: u(x) = x² + sin(6x) on [0, 1].
x = np.linspace(0, 1, 1000).reshape(-1, 1)
u = x**2 + np.sin(6.0 * x)

X = qewton.Variable("x", 1)
U = qewton.Variable("u", 1)
dataset = qewton.ArrayLikeDataSet(
    data=[backend.build_tensor(x, qewton.Float32), backend.build_tensor(u, qewton.Float32)],
    data_configs=[
        qewton.DataConfiguration(qewton.BatchAxes(1000), qewton.FeatureAxes(X)),
        qewton.DataConfiguration(qewton.BatchAxes(1000), qewton.FeatureAxes(U)),
    ],
)
data_loader = qewton.DataLoader(data_set=dataset, batch_size=250)

model = qewton.FCN(in_neurons=X, hidden_neurons=50, out_neurons=U, n_hidden_layers=4,
                   activation=qewton.bb.Tanh)
constraint = qewton.MSEConstraint()

graph = qewton.Graph()
graph.connect(data_loader.get_output_port(X), model)
graph.connect(model, constraint.input_1)
graph.connect(data_loader.get_output_port(U), constraint.input_2)

trainer = qewton.optim.GraphBasedTrainer(
    optimization_phases=[
        qewton.optim.OptimizationPhase(optimizer=qewton.optim.Adam(), lr=1e-3,
                                       max_iterations=args.iterations),
        qewton.optim.OptimizationPhase(optimizer=qewton.optim.LBFGS(), lr=0.1,
                                       max_iterations=max(1, args.iterations // 10),
                                       optimizer_args={"max_eval": 10}),
    ],
    graphs=[graph],
    training_objectives=[constraint],
    device=device,
    enable_logging=False,
    compile=True,
)
trainer.run()

prediction = backend.to_numpy(model(backend.to(backend.build_tensor(x, qewton.Float32), device)))
error = np.linalg.norm(prediction - u) / np.linalg.norm(u)
print(f"{args.backend}: relative L2 error {error:.2e}")
