"""What the ranks of `test_matrix_parallel` run. Kept apart from the tests:
every rank imports this module, so it imports no backend library."""

from __future__ import annotations

import os
import time

import numpy as np

from qewton.config import dtypes as qd
from qewton.config.devices import cpu


def collectives(backend, device=cpu) -> dict:
    """What this rank sees of the world and the collectives on values on
    `device`, as NumPy."""
    parallel = backend.parallel
    rank = parallel.rank()
    x = backend.build_tensor(np.arange(3) + 10.0 * rank, qd.Float32, device)
    grid = backend.build_tensor(np.full((2, 1), float(rank)), qd.Float32, device)
    seen = {
        "rank": rank,
        "world": parallel.world(),
        "sum": parallel.all_reduce(x, "sum"),
        "max": parallel.all_reduce(x, "max"),
        "min": parallel.all_reduce(x, "min"),
        "gather": parallel.all_gather(x),
        "gather_axis_1": parallel.all_gather(grid, axis=1),
        "from_first": parallel.broadcast(x, 0),
        "from_last": parallel.broadcast(x, parallel.world() - 1),
    }
    return {key: value if isinstance(value, int) else np.asarray(backend.to_numpy(value)) for key, value in seen.items()}


def collectives_on_both(backend) -> tuple[dict, dict, str]:
    """The collectives on values on the rank's GPU and on the host, and the
    device of a result on the GPU."""
    from qewton.config.devices import cuda

    on_gpu = backend.parallel.all_reduce(backend.build_tensor(np.ones(2), qd.Float32, cuda(0)))
    return collectives(backend, cuda(0)), collectives(backend, cpu), str(backend.device_of(on_gpu))


# region: failures


def fails_on_rank_1(backend):
    if backend.parallel.rank() == 1:
        raise ValueError("rank 1 failed")
    # rank 0 waits for rank 1 in a collective that never comes
    backend.parallel.all_reduce(backend.build_tensor(np.ones(1), qd.Float32))
    time.sleep(600)


def crashes_on_rank_1(backend):
    if backend.parallel.rank() == 1:
        os._exit(3)
    time.sleep(600)


def sleeps(backend):
    time.sleep(600)


def sleeps_after_writing_its_pid(backend, directory: str):
    with open(os.path.join(directory, f"rank{backend.parallel.rank()}"), "w") as file:
        file.write(str(os.getpid()))
    time.sleep(600)


# endregion
