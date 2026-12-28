"""Test matrix of the placement of nodes (graphs P1): kind of node ×
placement, and graph × way of placing it over ranks.

A node keeps the placement it was given; its device in this process, the
part of the samples a source provides and what a run divides follow from
it.
"""

import copy

import pytest
from backend_registry import DL_BACKEND_PARAMS
from parallel_cases import _graphs, losses, node_placements

from qewton.backends import use_backend
from qewton.backends.parallel import run_on_ranks
from qewton.config.devices import DataParallel, cpu, cuda, cuda_available
from qewton.data.dataloaders.base import DataNode
from qewton.graphs.control_nodes.graph_node import GraphNode
from qewton.optim.trainer.graph_trainer import _nodes_inside

needs_gpu = pytest.mark.skipif(not cuda_available(), reason="needs a GPU")

#: name -> (what `to` is given, the placement kept, the device).
PLACEMENTS = {
    "device": (cpu, cpu, cpu),
    "name": ("cpu", cpu, cpu),
    "one rank": (DataParallel([cpu]), DataParallel([cpu]), cpu),
    "gpu": pytest.param("cuda:0", cuda(0), cuda(0), marks=needs_gpu),
    "one rank on a gpu": pytest.param(
        DataParallel([cuda(0)]), DataParallel([cuda(0)]), cuda(0), marks=needs_gpu
    ),
}

#: Graphs of `parallel_cases` holding a loader or a sampler, a model
#: (a GraphNode with parameters inside) and constraints.
GRAPHS = ("fcn-data", "pinn")


def _params():
    for name, case in PLACEMENTS.items():
        yield pytest.param(*getattr(case, "values", case), marks=getattr(case, "marks", ()), id=name)


def _graph(backend, name):
    graph, _ = _graphs(backend)[name]()
    graph.setup()
    return graph


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("name", GRAPHS)
@pytest.mark.parametrize("given, placement, device", _params())
def test_every_node_keeps_its_placement(backend, name, given, placement, device):
    with use_backend(backend):
        for node in _graph(backend, name).nodes:  # one by one
            node.to(given)
            for each in _nodes_inside([node]):
                assert (each.placement, each.device) == (placement, device), each.name
        graph = _graph(backend, name)
        graph.to(given)
        for node in _nodes_inside(graph.nodes):
            assert (node.placement, node.device) == (placement, device), node.name
        graph.run()


@pytest.mark.parametrize("name", GRAPHS)
def test_a_node_never_placed(name):
    """A source provides its data on the CPU; the others follow their inputs."""
    backend = DL_BACKEND_PARAMS[0].values[0]
    with use_backend(backend):
        for node in _nodes_inside(_graph(backend, name).nodes):
            assert node.placement == (cpu if isinstance(node, DataNode) else None), node.name


def test_a_move_to_a_backend_keeps_the_placement():
    backend = DL_BACKEND_PARAMS[0].values[0]
    with use_backend(backend):
        graph = _graph(backend, "fcn-data")
        graph.to(DataParallel([cpu]))
        graph.to(backend=backend)
        assert {node.placement for node in _nodes_inside(graph.nodes)} == {DataParallel([cpu])}


def test_a_copy_keeps_no_placement_of_its_inner_graph_apart():
    """What a GraphNode holds is placed like the node, after a copy too."""
    backend = DL_BACKEND_PARAMS[0].values[0]
    with use_backend(backend):
        graph = _graph(backend, "fcn-data")
        graph.to(cpu)
        model = copy.deepcopy(next(node for node in graph.nodes if isinstance(node, GraphNode)))
        assert len({node.placement for node in _nodes_inside([model])}) == 1


@pytest.mark.parametrize("name", GRAPHS)
def test_a_source_over_ranks_that_do_not_run_is_an_error(name):
    backend = DL_BACKEND_PARAMS[0].values[0]
    with use_backend(backend):
        graph = _graph(backend, name)
        source = next(node for node in graph.nodes if isinstance(node, DataNode))
        with pytest.raises(ValueError, match="placed over 2 devices but runs on 1 ranks"):
            source.to(DataParallel([cpu, cpu]))
        with pytest.raises(ValueError, match="placed over 2 devices but runs on 1 ranks"):
            graph.to(DataParallel([cpu, cpu]))
        assert {node.placement for node in graph.nodes} == {cpu, None}  # nothing moved
        graph.run()


@pytest.mark.parametrize("name", GRAPHS)
def test_nodes_placed_one_by_one_over_ranks_run_like_the_graph(name):
    backend = DL_BACKEND_PARAMS[0].values[0]
    expected = losses(backend, name, [cpu])["TRAIN"][0]
    for one_by_one in (False, True):
        ranks = run_on_ranks(
            node_placements, [cpu, cpu], backend, args=(backend, name, [cpu, cpu], one_by_one), timeout=600
        )
        for rank, (placements, parts, loss) in enumerate(ranks):
            assert {placement for _, placement, _ in placements} == {DataParallel([cpu, cpu])}
            assert {device for *_, device in placements} == {cpu}
            assert set(parts) == {(rank, 2)}
            assert loss == pytest.approx(float(expected), rel=1e-5)
