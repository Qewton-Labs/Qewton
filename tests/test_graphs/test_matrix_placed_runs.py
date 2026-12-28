"""Test matrix of runs placed over several ranks: backend × graph × number
of ranks (graphs RU9, data DA1, backends T9).

Every graph runs placed over N CPU ranks (`DataParallel`), two runs per
phase, uncompiled and compiled (a reduction combining across the ranks
runs apart from the compiled regions); every rank gets the losses of a run
of its own on one device, up to rounding: sources provide the rank's part of their samples and reductions
combine across the ranks, means weighted by the sizes of the parts. On 3
ranks the parts are of unequal size (8 samples: 3, 3, 2). A random sampler draws only its rank's part,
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
WORLDS = {"TorchBackend": (2, 3, 4), "JaxBackend": (2, 3), "TensorflowBackend": (2, 3)}

#: (samples, ranks) -> the sizes of the parts of the ranks, in order.
PARTS = {
    (8, 2): (4, 4),
    (8, 3): (3, 3, 2),
    (16, 3): (6, 5, 5),
    (5, 4): (2, 1, 1, 1),
    (4, 4): (1, 1, 1, 1),
}


def _marks(param) -> tuple:
    """The marks of a backend's cases: those other than torch are slow (one
    that is not installed is skipped already)."""
    (backend,) = param.values
    if backend is None or backend.__name__ == "TorchBackend":
        return param.marks
    return (*param.marks, pytest.mark.slow)


def _params():
    for param in DL_BACKEND_PARAMS:
        for world in WORLDS[param.id]:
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
    from every rank, parts of unequal size too (3 ranks): every rank gets
    the value of a run on one rank."""
    expected = whole_values(backend, [cpu])
    results = run_on_ranks(whole_values, [cpu] * 3, backend, args=(backend, [cpu] * 3), timeout=900)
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


def _loader(world: int, rank: int = 0):
    """The data loader of fcn-data (batches of 8) providing the part of
    `rank` among `world` ranks, in training."""
    from qewton.backends import backend_named
    from qewton.data.dataloaders.base import DataNode
    from qewton.optim.base import EvaluationPhase

    torch = backend_named("torch")
    with use_backend(torch):
        graph, _ = _graphs(torch)["fcn-data"]()
        graph.setup()
    loader = next(node for node in graph.nodes if isinstance(node, DataNode))
    loader.provide_part(rank, world)
    loader.set_mode(EvaluationPhase.TRAIN)
    return loader


@pytest.mark.parametrize("samples, world", PARTS)
def test_the_parts_of_the_ranks_cover_the_samples_in_order(samples, world):
    parts = []
    for rank in range(world):
        loader = _loader(world, rank)
        parts.append(loader._part_of(samples))
        assert loader.equal_parts == (len(set(PARTS[samples, world])) == 1)
    assert tuple(part.stop - part.start for part in parts) == PARTS[samples, world]
    assert [part.start for part in parts] == [0, *(part.stop for part in parts[:-1])]
    assert parts[-1].stop == samples


def test_a_batch_smaller_than_the_ranks_raises():
    with pytest.raises(ValueError, match="provides 8 samples, fewer than its 9 ranks"):
        _loader(9).forward()
