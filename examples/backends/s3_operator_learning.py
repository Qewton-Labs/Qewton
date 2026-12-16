"""Operator learning with FNO, DeepONet and PCANet, in any backend.

Each model learns the integrator f ↦ u, u(x) = ∫₀ˣ f(s) ds on [0, 1], from
random functions f (sums of sines and polynomials) on a grid of 64 points,
and reports its relative error on test functions. The backend is chosen
once, by name (``torch``, ``jax`` or ``tensorflow``); the rest of the
script is the same for every backend.

    python examples/backends/s3_operator_learning.py --backend jax
"""

import argparse

import numpy as np

import qewton

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--backend", default="torch", choices=["torch", "jax", "tensorflow"])
parser.add_argument("--iterations", type=int, default=2000, help="Adam steps per model")
args = parser.parse_args()

# The one place where the backend is chosen.
backend = qewton.backends.backend_named(args.backend)
qewton.backends.set_backend(backend)
qewton.backends.set_seed(0)
device = qewton.cuda(0) if qewton.cuda(0) in backend.available_devices() else qewton.cpu

# Data: 1000 training and 200 test functions f with their integrals u.
N_TRAIN, N_TEST, N_X = 1000, 200, 64
rng = np.random.default_rng(0)
x = np.linspace(0, 1, N_X)
coefficients = rng.normal(size=(N_TRAIN + N_TEST, 5))
f = (coefficients[:, :1] * np.sin(2 * np.pi * (x + coefficients[:, 1:2]))
     + coefficients[:, 2:3] * x + coefficients[:, 3:4] * x**2 + coefficients[:, 4:5])
u = np.concatenate([np.zeros((len(f), 1)), np.cumsum((f[:, 1:] + f[:, :-1]) / 2 * (x[1] - x[0]), 1)], 1)

F, X, U = qewton.Variable("f", 1), qewton.Variable("x", 1), qewton.Variable("u", 1)


def tensor(values):
    return backend.build_tensor(values, qewton.Float32)


def loader(data_set, test_data_set):
    return qewton.DataLoader(data_set=data_set, test_data_set=test_data_set, batch_size=100)


def fno():
    """FNO on fields (batch, channel, grid) of one channel."""
    config = lambda n: qewton.DataConfiguration(  # noqa: E731
        qewton.BatchAxes(n), qewton.FeatureAxes(shape=(1,)), qewton.GeometryAxes(shape=(N_X,)))
    sets = [qewton.ArrayLikeDataSet([tensor(f[part, None]), tensor(u[part, None])],
                                    [config(len(f[part])), config(len(f[part]))])
            for part in (slice(0, N_TRAIN), slice(N_TRAIN, None))]
    data = loader(*sets)
    model = qewton.FNO(n_modes=(16,), in_channels=1, out_channels=1, hidden_channels=32, n_layers=4)
    return data, model, [(data.output_ports[0], model.input_ports[0])], data.output_ports[1]


def deeponet():
    """DeepONet: the branch net takes f on the grid, the trunk net the points."""
    sets = [qewton.GridDataSet(
        data=[tensor(f[part, :, None]), tensor(np.broadcast_to(x[:, None], (len(f[part]), N_X, 1))),
              tensor(u[part, :, None])],
        feature_variables=[F, X, U], geometry_variable=X, point_grid=tensor(x[:, None]))
        for part in (slice(0, N_TRAIN), slice(N_TRAIN, None))]
    data = loader(*sets)
    model = qewton.FCNDeepONet(trunk_input=X, branch_input=F, output=U, trunk_hidden_neurons=64,
                               branch_hidden_neurons=64, trunk_hidden_layers=3, branch_hidden_layers=3,
                               intermediate_neurons=32)
    inputs = [(data.get_output_port(F), model.branch_port), (data.get_output_port(X), model.trunk_port)]
    return data, model, inputs, data.get_output_port(U)


def pcanet():
    """PCANet: an FCN between the principal components of f and of u,
    fitted to the training data when the graph is set up."""
    config = lambda variable, n: qewton.DataConfiguration(  # noqa: E731
        qewton.BatchAxes(n), qewton.GeometryAxes(shape=(N_X,)), qewton.FeatureAxes(variable))
    sets = [qewton.ArrayLikeDataSet([tensor(f[part, :, None]), tensor(u[part, :, None])],
                                    [config(F, len(f[part])), config(U, len(f[part]))])
            for part in (slice(0, N_TRAIN), slice(N_TRAIN, None))]
    data = loader(*sets)
    model = qewton.PCANet(F, U, pca_n_input=16, pca_n_output=16, data_source_node=data,
                          fcn_hidden_layers=3, fcn_hidden_neurons=64)
    # the second input takes u, to fit the principal components of the outputs
    inputs = [(data.get_output_port(F), model.input_ports[0]), (data.get_output_port(U), model.input_ports[1])]
    return data, model, inputs, data.get_output_port(U)


for name, build in {"FNO": fno, "DeepONet": deeponet, "PCANet": pcanet}.items():
    data, model, inputs, target = build()
    constraint = qewton.MSEConstraint()
    graph = qewton.Graph()
    for source, model_input in inputs:
        graph.connect(source, model_input)
    graph.connect(model.output_ports[0], constraint.input_1)
    graph.connect(target, constraint.input_2)

    trainer = qewton.optim.GraphBasedTrainer(
        optimization_phases=[qewton.optim.OptimizationPhase(optimizer=qewton.optim.Adam(), lr=1e-3,
                                                            max_iterations=args.iterations)],
        graphs=[graph],
        training_objectives=[constraint],
        device=device,
        enable_logging=False,
        compile=True,
    )
    trainer.run()

    graph.run(qewton.EvaluationPhase.TEST, keep=[model.output_ports[0], target])
    prediction = backend.to_numpy(graph.value_of(model.output_ports[0]))
    reference = backend.to_numpy(graph.value_of(target))
    error = np.linalg.norm(prediction - reference) / np.linalg.norm(reference)
    print(f"{args.backend} {name}: relative L2 error {error:.2e}")
