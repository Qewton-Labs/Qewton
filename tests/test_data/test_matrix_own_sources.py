"""Test matrix of sources a user writes: a random and a deterministic one,
which only declare their output and make `n` samples, × backend: the size of
a batch follows the phase, a random source draws from the key of the step,
and the ranks take their parts."""

import numpy as np
import pytest
from backend_registry import BACKEND_PARAMS

from qewton.config.axes import AxesDim, BatchAxes, FeatureAxes
from qewton.config.data_configurations import DataConfiguration
from qewton.config.dtypes import Float32
from qewton.config.variables import Variable
from qewton.data.dataloaders.base import DataNode
from qewton.graphs.graphs import Graph
from qewton.graphs.node_properties import NodeProperty
from qewton.graphs.nodes import OutputPort
from qewton.optim.base import EvaluationPhase

TRAIN, VALIDATION = EvaluationPhase.TRAIN, EvaluationPhase.VALIDATION
Z = Variable("z", 2)


class Counter(DataNode):
    """Gives the numbers from the step on."""

    def __init__(self, n, backend, validation_batch_size=None):
        super().__init__(n, backend=backend, validation_batch_size=validation_batch_size)
        self.axes = BatchAxes(AxesDim(self._phase_batch_size))
        self._output_ports = [OutputPort(DataConfiguration(self.axes, FeatureAxes(Z)), self, name="z")]

    @property
    def sample_axes(self):
        return self.axes

    def samples(self, n):
        rows = np.arange(n, dtype=np.float32)[:, None] + (self.step or 0)
        return self.backend.build_tensor(np.repeat(rows, 2, axis=1), Float32, self.device)


class Noise(Counter):
    properties = DataNode.properties | {NodeProperty.RANDOM}

    def samples(self, n):
        return self.backend.random.normal((n, 2), device=self.device)


def _run(source, phase=TRAIN, step=0):
    graph = Graph()
    graph.add_node(source)
    graph.setup()
    graph.seed(3)
    graph.run(phase, step=step)
    return np.asarray(source.backend.to_numpy(graph.value_of(source.output_ports[0])))


@pytest.mark.parametrize("source", [Counter, Noise])
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_a_step_gives_its_samples_again_in_the_size_of_the_phase(backend, source):
    first = _run(source(5, backend, validation_batch_size=3), step=4)
    assert first.shape == (5, 2)
    np.testing.assert_array_equal(first, _run(source(5, backend), step=4))
    assert not np.allclose(first, _run(source(5, backend), step=5))
    assert _run(source(5, backend, validation_batch_size=3), VALIDATION).shape == (3, 2)


@pytest.mark.parametrize("source, equal_one_rank", [(Counter, True), (Noise, False)])
@pytest.mark.parametrize("backend", BACKEND_PARAMS)
def test_ranks_take_or_draw_their_part(backend, source, equal_one_rank):
    parts = []
    for rank in range(2):
        node = source(5, backend)
        node.provide_part(rank, 2)
        parts.append(np.asarray(backend.to_numpy(node.forward())))
    assert [len(part) for part in parts] == [3, 2]
    whole = np.asarray(backend.to_numpy(source(5, backend).forward()))
    assert np.array_equal(np.concatenate(parts), whole) == equal_one_rank
