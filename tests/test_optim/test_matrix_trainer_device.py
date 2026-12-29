"""Test matrix of the `device` of a trainer: device given × nodes placed
before (graphs P7). Given, it places every node; without, every node stays
where it is, and nodes never placed compute on the CPU. The devices of a
training with several are those of `test_matrix_transfers`."""

import numpy as np
import pytest
import torch
from backend_registry import DL_BACKEND_PARAMS
from parallel_cases import _graphs

from qewton.backends import use_backend
from qewton.config.devices import DataParallel, cpu, cuda
from qewton.graphs.control_nodes.graph_node import nodes_inside
from qewton.optim import LBFGS, Adam, GraphBasedTrainer, OptimizationPhase
from qewton.optim.trainer.callbacks.base_callback import Callback

G0 = cuda(0)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

#: (device given, placement before) -> where the parameters are trained
DEVICES = {
    ("none", "never placed"): (None, None, cpu),
    ("none", "on the CPU"): (None, cpu, cpu),
    ("none", "on the GPU"): (None, G0, G0),
    ("cpu", "on the GPU"): ("cpu", G0, cpu),
    ("cuda", "never placed"): ("cuda", None, G0),
    ("cuda", "on the CPU"): (G0, cpu, G0),
}


def _cases():
    for name, case in DEVICES.items():
        yield pytest.param(*case, id="-".join(name), marks=needs_gpu if G0 in case else ())


def _trainer(graph, loss, tmp_path, optimizer=Adam, **settings):
    phase = OptimizationPhase(optimizer=optimizer(), lr=0.01, max_iterations=3)
    return GraphBasedTrainer([phase], [graph], [loss.node], save_path=str(tmp_path), enable_logging=False, **settings)


@pytest.mark.parametrize("device, before, trained_on", _cases())
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_where_a_training_runs(backend, device, before, trained_on, tmp_path):
    with use_backend(backend):
        graph, loss = _graphs(backend)["fcn-data"]()
        if before is not None:
            graph.to(before)
        placements = {node: node.placement for node in nodes_inside(graph.nodes)}
        trainer = _trainer(graph, loss, tmp_path, device=device)
        trainer.run(show_progress=False)
        assert {backend.device_of(value) for value in trainer.trainable_parameters.values()} == {trained_on}
        for node, placement in placements.items():
            assert node.placement == (placement if device is None else trained_on), node.name


#: name -> (placement of all nodes, of the loss, the error)
ERRORS = {
    "ranks that do not run": (DataParallel([cpu, cpu]), DataParallel([cpu, cpu]), "whose ranks do not run"),
    "ranks and one device": (DataParallel([cpu, cpu]), cpu, "all its nodes on one placement"),
}


@pytest.mark.parametrize("case", ERRORS)
def test_placements_a_training_does_not_start_with(case, tmp_path):
    backend = DL_BACKEND_PARAMS[0].values[0]
    everywhere, of_loss, message = ERRORS[case]
    with use_backend(backend):
        graph, loss = _graphs(backend)["fcn-data"]()
        for node in graph.nodes:
            node._placement = of_loss if node is loss.node else everywhere  # as in a rank that has ended
        with pytest.raises(ValueError, match=message):
            _trainer(graph, loss, tmp_path).run(show_progress=False)


class _Plots(Callback):
    """Draws the output of `model` on the CPU after every step."""

    def __init__(self, graph, model) -> None:
        super().__init__(priority=1)
        self.graph, self.model, self.drawn = graph, model, 0

    def on_train_step_end(self, state) -> None:
        self.graph.visualize(self.model.output_ports[0], device=cpu)
        self.drawn += 1


@needs_gpu
@pytest.mark.parametrize("optimizer", [Adam, LBFGS])
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_plot_on_another_device_leaves_a_training_as_it_was(backend, optimizer, tmp_path):
    """Drawn during a training on the GPU, on the CPU."""

    def values_after(plots):
        backend.random.set_seed(0)
        graph, loss = _graphs(backend)["pinn"]()
        graph.seed(0)
        graph.setup()
        graph.to(G0)
        model = next(node for node in graph.nodes if not node.trainable_parameters.empty)

        callback = _Plots(graph, model)
        trainer = _trainer(graph, loss, tmp_path, optimizer, callbacks=[callback] if plots else [])
        trainer.run(show_progress=False)
        assert callback.drawn == (3 if plots else 0)
        assert {node.placement for node in nodes_inside(graph.nodes)} == {G0}
        return [np.asarray(backend.to_numpy(node.trainable_parameters.values()[0]))
                for node in nodes_inside(graph.nodes) if type(node).__name__ == "ParameterNode"]

    with use_backend(backend):
        for value, alone in zip(values_after(True), values_after(False), strict=True):
            np.testing.assert_allclose(value, alone, atol=1e-6)
