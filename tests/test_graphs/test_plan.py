"""A graph's plan: its evaluation steps, evaluated as a function of given values."""

from __future__ import annotations

import pytest
import torch

from qewton.algorithms.building_blocks.math import Sin
from qewton.graphs.control_nodes.graph_node import FromFunctionNode
from qewton.graphs.graphs import Graph
from qewton.optim.base import EvaluationPhase


@pytest.fixture
def graph_and_ports():
    """A graph computing 2 sin(x) + x, with its input and output port."""
    node = FromFunctionNode(lambda x: Sin()(x) * 2.0 + x)
    graph = Graph()
    graph.add_node(node)
    graph.setup()
    return graph, node.input_ports[0], node.output_ports[0]


def test_a_plan_evaluates_without_changing_the_given_values(graph_and_ports):
    graph, port_in, port_out = graph_and_ports
    x = torch.linspace(0, 1, 5).reshape(-1, 1)
    given = {((), port_in): x}
    values = graph.plan.evaluate(given, EvaluationPhase.PREDICT)
    assert given == {((), port_in): x}
    assert len(values) > len(given)


def test_a_partial_plan_has_the_steps_of_its_owners_only(graph_and_ports):
    graph, _, _ = graph_and_ports
    owner = next(iter(graph.nodes))
    assert graph.plan.of({owner}).steps == graph.plan.steps
    assert graph.plan.of(set()).steps == ()


def test_evaluating_again_does_not_depend_on_the_last_run(graph_and_ports):
    _, port_in, _ = graph_and_ports
    node = port_in.node
    first, second = torch.zeros(3, 1), torch.ones(3, 1)
    result_first = node(first)
    result_second = node(second)
    torch.testing.assert_close(result_first, 2 * torch.sin(first) + first)
    torch.testing.assert_close(result_second, 2 * torch.sin(second) + second)
