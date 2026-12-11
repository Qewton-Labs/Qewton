"""Regions of a plan: in a compiled run, maximal runs of traceable steps run
as one function compiled by their backend, the other steps one by one in
between; steps without inputs (parameters) run first, uncompiled, so their
values are inputs of the compiled functions; a compiled region returns only
the values read after it and those kept."""

from __future__ import annotations

import pytest
import torch

from qewton.algorithms.building_blocks.math import Sin
from qewton.algorithms.building_blocks.parameters import ParameterNode
from qewton.backends import use_backend
from qewton.backends.torch.base import TorchBackend
from qewton.graphs.control_nodes.graph_node import FromFunctionNode
from qewton.graphs.control_nodes.wrapper_node import FunctionWrappingNode
from qewton.graphs.graphs import Graph
from qewton.optim.base import EvaluationPhase
from qewton.optim.parameters.trainable_parameters import TrainableParameters


@pytest.fixture
def counting():
    """A torch backend that counts the functions it compiles and their calls."""
    counts = {"compiled": 0, "calls": 0}

    def compile(cls, function, differentiated):
        counts["compiled"] += 1

        def compiled(inputs):
            counts["calls"] += 1
            return function(inputs)

        return compiled

    backend = type("CountingBackend", (TorchBackend,), {"compile": classmethod(compile)})
    return backend, counts


X = torch.linspace(0, 1, 5).reshape(-1, 1)


def _graph(backend):
    """A graph: x (a parameter) -> sin -> opaque doubling -> sin, and the
    traced node of the last three."""
    with use_backend(backend):
        doubling = FunctionWrappingNode(lambda x: 2.0 * x)
        node = FromFunctionNode(lambda x: Sin()(doubling(Sin()(x))))
        source = ParameterNode((5, 1), initial_value=X.clone())
    graph = Graph()
    graph.connect(source.output_ports[0], node.input_ports[0])
    graph.setup()
    return graph, node


def test_traceable_steps_form_compiled_regions_around_the_others(counting):
    backend, _ = counting
    graph, _ = _graph(backend)
    kinds = [(region.compiled, [type(step.node).__name__ for step in region.steps]) for region in graph.plan.regions]
    assert kinds == [
        (False, ["ParameterNode"]),
        (True, ["Sin"]),
        (False, ["FunctionWrappingNode"]),
        (True, ["Sin"]),
    ]


def test_compiled_regions_compute_the_same_and_compile_once_per_phase(counting):
    backend, counts = counting
    graph, node = _graph(backend)
    for _ in range(3):
        graph.run(compiled=True)
        output = graph.value_of(node.output_ports[0])
        torch.testing.assert_close(output, torch.sin(2.0 * torch.sin(X)))
    assert counts == {"compiled": 2, "calls": 6}
    graph.run(mode=EvaluationPhase.TRAIN, compiled=True)
    assert counts["compiled"] == 4


def test_runs_until_a_node_compile_once(counting):
    backend, counts = counting
    graph, node = _graph(backend)
    for _ in range(3):
        graph.run(compiled=True, until=node)
    assert counts == {"compiled": 2, "calls": 6}


def test_an_uncompiled_run_runs_step_by_step(counting):
    backend, counts = counting
    graph, node = _graph(backend)
    graph.run()
    torch.testing.assert_close(graph.value_of(node.output_ports[0]), torch.sin(2.0 * torch.sin(X)))
    assert counts == {"compiled": 0, "calls": 0}


def test_a_run_reported_node_by_node_runs_step_by_step(counting):
    backend, counts = counting
    graph, _ = _graph(backend)
    graph.run(on_node_done=lambda node: None, compiled=True)
    assert counts["calls"] == 0


def _first_sin(graph):
    return graph.plan.regions[1].steps[0].node


def test_a_compiled_run_keeps_what_is_read_later_and_what_is_asked_for(counting):
    backend, _ = counting
    graph, node = _graph(backend)
    sin = _first_sin(graph)
    graph.run(compiled=True, keep=[node.output_ports[0]])
    torch.testing.assert_close(graph.value_of(node.output_ports[0]), torch.sin(2.0 * torch.sin(X)))
    # read by the opaque doubling after the first region
    torch.testing.assert_close(graph.value_of(sin.output_ports[0], within=(node,)), torch.sin(X))


def test_a_value_not_kept_raises_until_a_run_keeps_it(counting):
    backend, _ = counting
    graph, node = _graph(backend)
    graph.run()  # keeps everything
    graph.run(compiled=True, keep=[])
    with pytest.raises(ValueError, match="not kept"):
        graph.value_of(node.output_ports[0])
    graph.run(compiled=True)
    torch.testing.assert_close(graph.value_of(node.output_ports[0]), torch.sin(2.0 * torch.sin(X)))


def test_an_evaluation_after_a_run_that_kept_nothing_gives_every_value(counting):
    backend, _ = counting
    graph, node = _graph(backend)
    graph.run(compiled=True, keep=[])
    graph.evaluate({}, [node.output_ports[0]])
    torch.testing.assert_close(graph.value_of(node.output_ports[0]), torch.sin(2.0 * torch.sin(X)))


@pytest.mark.parametrize("compiled", [False, True])
def test_a_constant_run_keeps_every_value_without_derivative_records(counting, compiled):
    backend, _ = counting
    graph, node = _graph(backend)
    sin = _first_sin(graph)
    graph.run(compiled=compiled)
    assert graph.value_of(node.output_ports[0]).requires_grad
    graph.run(compiled=compiled, constant=True)
    for value in (graph.value_of(node.output_ports[0]), graph.value_of(sin.output_ports[0], within=(node,))):
        assert value.grad_fn is None and not value.requires_grad
    torch.testing.assert_close(graph.value_of(node.output_ports[0]), torch.sin(2.0 * torch.sin(X)))


def test_updated_parameters_reach_the_next_compiled_run(counting):
    backend, _ = counting
    graph, node = _graph(backend)
    parameter = graph.plan.regions[0].steps[0].node
    graph.run(compiled=True)
    parameter.set_trainable_parameter(TrainableParameters(parameter, 2 * X))
    graph.run(compiled=True)
    torch.testing.assert_close(graph.value_of(node.output_ports[0]), torch.sin(2.0 * torch.sin(2 * X)))


def test_every_region_of_a_large_graph_is_compiled():
    """torch keeps a limited number of compiled variants per Python function,
    and all regions (here all different) run the plan's one function."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()  # counts and caches of torch.compile from earlier tests
    with use_backend(TorchBackend):
        doublings = [FunctionWrappingNode(lambda x: 2.0 * x) for _ in range(11)]

        def chain(x):  # region k applies sin k + 1 times
            for k, doubling in enumerate(doublings):
                for _ in range(k + 1):
                    x = Sin()(x)
                x = doubling(x)
            return Sin()(x)

        node = FromFunctionNode(chain)
        source = ParameterNode((5, 1), initial_value=X.clone())
    graph = Graph()
    graph.connect(source.output_ports[0], node.input_ports[0])
    graph.setup()
    compiled_regions = sum(region.compiled for region in graph.plan.regions)
    assert compiled_regions == 12
    before = counters["stats"]["unique_graphs"]
    graph.run(compiled=True, keep=[node.output_ports[0]])
    assert counters["stats"]["unique_graphs"] - before == compiled_regions
    expected = X
    for k in range(11):
        for _ in range(k + 1):
            expected = torch.sin(expected)
        expected = 2.0 * expected
    torch.testing.assert_close(graph.value_of(node.output_ports[0]), torch.sin(expected))
