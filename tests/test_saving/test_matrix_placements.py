"""Test matrix of saved placements (config V3): placement × written ×
applied. They are written and applied only when asked."""

import pytest
import torch
from backend_registry import DL_BACKEND_PARAMS
from parallel_cases import _graphs

from qewton.backends import use_backend
from qewton.config.devices import DataParallel, cpu, cuda
from qewton.config.saving.callables import load, save
from qewton.graphs.control_nodes.graph_node import nodes_inside

G0 = cuda(0)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

#: name -> (the graph's placement, that of its model)
PLACED = {
    "never placed": (None, None),
    "one device": (G0, G0),
    "two devices": (cpu, G0),
    "a rank": (DataParallel([cpu]), DataParallel([cpu])),
}


def _saved(backend, case, path, **settings):
    everywhere, of_model = PLACED[case]
    graph, _ = _graphs(backend)["pinn"]()
    graph.setup()
    if everywhere is not None:
        graph.to(everywhere)
        next(node for node in graph.nodes if not node.trainable_parameters.empty).to(of_model)
    save(graph, path, **settings)
    return graph


def _by_name(graph):
    return sorted((node.name, str(node.placement)) for node in nodes_inside(graph.nodes))


def _params():
    return [pytest.param(case, marks=needs_gpu if G0 in placed else ()) for case, placed in PLACED.items()]


@pytest.mark.parametrize("written", [False, True])
@pytest.mark.parametrize("case", _params())
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_a_loaded_graph_is_not_placed_unless_asked(backend, case, written, tmp_path):
    with use_backend(backend):
        _saved(backend, case, tmp_path / "graph", placements=written)
        loaded = load(tmp_path / "graph")
        assert not {node.placement for node in nodes_inside(loaded.nodes)} - {None, cpu}
        loaded.run()


@pytest.mark.parametrize("case", _params())
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_placements_come_back_when_asked(backend, case, tmp_path):
    with use_backend(backend):
        graph = _saved(backend, case, tmp_path / "graph", placements=True)
        loaded = load(tmp_path / "graph", placements=True)
        assert _by_name(loaded) == _by_name(graph)
        loaded.run()


def test_placements_not_written_are_an_error(tmp_path):
    backend = DL_BACKEND_PARAMS[0].values[0]
    with use_backend(backend):
        _saved(backend, "a rank", tmp_path / "graph")
        with pytest.raises(ValueError, match="saved without placements"):
            load(tmp_path / "graph", placements=True)
