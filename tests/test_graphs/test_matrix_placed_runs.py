"""Test matrix of runs placed over several ranks: backend × graph × number
of ranks (backends SPEC MR3, MT1).

Every graph runs placed over N CPU ranks (`DataParallel`), two runs per
phase, uncompiled and compiled (a reduction combining across the ranks
runs apart from the compiled regions); every rank gets the losses of a run
of its own on one device, up to rounding: sources provide the rank's part of their samples and reductions
combine across the ranks. A random sampler draws only its rank's part,
from a key of its own: other points than on one rank, as many in all. Each backend and number of ranks starts its ranks
once for all graphs (a rank starts in 8–24 s); torch runs in the normal
suite, JAX and TensorFlow with `--slow`.
"""

import numpy as np
import pytest
from backend_registry import DL_BACKEND_PARAMS
from parallel_cases import _graphs, all_losses, drawn_points, whole_values

from qewton.backends.parallel import run_on_ranks
from qewton.backends import use_backend
from qewton.config.devices import DataParallel, cpu

#: backend -> the numbers of ranks it runs with.
WORLDS = {"TorchBackend": (2, 4), "JaxBackend": (2,), "TensorflowBackend": (2,)}


def _marks(param) -> tuple:
    """The marks of a backend's cases: those other than torch are slow."""
    (backend,) = param.values
    return param.marks if backend.__name__ == "TorchBackend" else (*param.marks, pytest.mark.slow)


def _params():
    for param in DL_BACKEND_PARAMS:
        for world in WORLDS[param.values[0].__name__]:
            yield pytest.param(param.values[0], world, marks=_marks(param), id=f"{param.id}-{world}")


@pytest.mark.parametrize("backend, world", _params())
def test_a_run_over_ranks_gives_the_losses_of_one_rank(backend, world):
    expected = all_losses(backend, [cpu])
    results = run_on_ranks(all_losses, [cpu] * world, backend, args=(backend, [cpu] * world), timeout=900)
    for rank, seen in enumerate(results):
        for case, by_mode in expected.items():
            for mode, values in by_mode.items():
                np.testing.assert_allclose(seen[case][mode], values, rtol=1e-5, err_msg=f"rank {rank}, {case}, {mode}")


@pytest.mark.parametrize(
    "backend", [pytest.param(*p.values, marks=_marks(p), id=p.id) for p in DL_BACKEND_PARAMS]
)
def test_the_value_of_a_divided_port_is_gathered_whole(backend):
    """`value_of` gathers a value holding the rank's part of the samples
    from every rank: every rank gets the value of a run on one rank."""
    expected = whole_values(backend, [cpu])
    results = run_on_ranks(whole_values, [cpu, cpu], backend, args=(backend, [cpu, cpu]), timeout=900)
    for rank, seen in enumerate(results):
        for case, value in expected.items():
            np.testing.assert_allclose(seen[case], value, rtol=1e-5, atol=1e-6, err_msg=f"rank {rank}, {case}")


@pytest.mark.parametrize(
    "backend", [pytest.param(*p.values, marks=_marks(p), id=p.id) for p in DL_BACKEND_PARAMS]
)
def test_a_random_sampler_draws_the_part_of_its_rank(backend):
    """Each rank draws its half; `value_of` gathers the points of both."""
    one, _ = drawn_points(backend, [cpu])
    results = run_on_ranks(drawn_points, [cpu, cpu], backend, args=(backend, [cpu, cpu]), timeout=600)
    (gathered, loss), (other, other_loss) = results
    np.testing.assert_array_equal(gathered, other)  # the same on both ranks
    assert gathered.shape == one.shape
    first, second = np.split(gathered, 2)
    assert not np.allclose(first, second)
    assert ((gathered >= 0) & (gathered <= 1)).all()
    assert loss == other_loss  # the loss over all points


def test_a_placement_over_ranks_needs_its_ranks():
    from qewton.backends import backend_named

    torch = backend_named("torch")
    with use_backend(torch):
        graph, _ = _graphs(torch)["fcn-data"]()
        graph.setup()
        with pytest.raises(ValueError, match="placed over 2 devices but runs on 1 ranks"):
            graph.to(DataParallel([cpu, cpu]))


def test_a_batch_that_does_not_divide_into_the_ranks_raises():
    from qewton.backends import backend_named
    from qewton.data.dataloaders.base import DataNode
    from qewton.optim.base import EvaluationPhase

    torch = backend_named("torch")
    with use_backend(torch):
        graph, _ = _graphs(torch)["fcn-data"]()
        graph.setup()
        loader = next(node for node in graph.nodes if isinstance(node, DataNode))
        loader.provide_part(0, 3)
        loader.set_mode(EvaluationPhase.TRAIN)
        with pytest.raises(ValueError, match="do not divide into equal parts for 3 ranks"):
            loader.forward()
