import numpy as np

import qewton

# The default backend (torch if installed); see examples/backends for
# choosing another one.
backend = qewton.backends.backend_in_use()
device = qewton.cuda(0) if qewton.cuda(0) in backend.available_devices() else qewton.cpu

x = np.linspace(0, 1, 1000).reshape(-1, 1)
x_data = backend.build_tensor(x, qewton.Float32)
u_data = backend.build_tensor(x**2 + np.sin(6.0 * x), qewton.Float32)

X = qewton.config.Variable("x", 1)
U = qewton.config.Variable("u", 1)

input_config = qewton.config.DataConfiguration(
    qewton.config.BatchAxes(1000), qewton.config.FeatureAxes(X)
)
output_config = qewton.config.DataConfiguration(
    qewton.config.BatchAxes(1000), qewton.config.FeatureAxes(U)
)

dataset = qewton.data.ArrayLikeDataSet(
    data=[x_data, u_data], data_configs=[input_config, output_config]
)

data_loader = qewton.data.DataLoader(
    data_set=dataset,
    batch_size=1000,
    splitting_ratio=(1.0, 0.0, 0.0),
    shuffle_data=False,
)

model = qewton.algorithms.FCN(
    in_neurons=1,
    hidden_neurons=50,
    out_neurons=1,
    n_hidden_layers=6,
    activation=qewton.bb.Tanh,
)

constraint = qewton.constraints.MSEConstraint()
computation_graph = qewton.Graph()

computation_graph.connect(data_loader.get_output_port(X), model)
computation_graph.connect(model, constraint.input_1)
computation_graph.connect(data_loader.get_output_port(U), constraint.input_2)

computation_graph.setup()

adam_phase = qewton.optim.OptimizationPhase(
    optimizer=qewton.optim.Adam(),
    lr=0.001,
    max_iterations=2000,
)

lbfgs_phase = qewton.optim.OptimizationPhase(
    optimizer=qewton.optim.LBFGS(),
    lr=0.1,
    max_iterations=50,
    optimizer_args={"max_eval": 10},
)

trainer = qewton.optim.GraphBasedTrainer(
    optimization_phases=[adam_phase, lbfgs_phase],
    graphs=[computation_graph],
    training_objectives=[constraint],
    device=device,
)

trainer.run()
