import pytest
import torch

from qewton.algorithms.dl_models.harmonic_fcn import HarmonicFCN
from qewton.config.variables import Variable
from qewton.optim.parameters.hyperparameter_base import HyperParameter

#: how the dimension 2 of the input is given
INPUT_DIMS = {
    "int": 2,
    "variable": Variable("x", 2),
    "hyperparameter": HyperParameter.from_value(2, "dimension"),
}


@pytest.mark.parametrize("include_input, features", [(True, 14), (False, 12)])
@pytest.mark.parametrize("input_dim", INPUT_DIMS.values(), ids=INPUT_DIMS)
def test_the_input_dimension_sizes_the_network(input_dim, include_input, features):
    """Sine and cosine of 3 frequencies per component, with or without the
    input itself."""
    network = HarmonicFCN(input_dim, 8, Variable("u", 1), 1, 3, include_input=include_input)
    assert network.in_neurons.value == 2
    network.setup()
    assert network.embedding(torch.rand(5, 2)).shape == (5, features)
    assert network(torch.rand(5, 2)).shape == (5, 1)
