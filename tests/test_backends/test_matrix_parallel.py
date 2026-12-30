"""Test matrix of parallel runs on the CPU (backends REQUIREMENTS R21, R22, T9):
backend × number of ranks, started by a controller and by a launcher.

Every rank runs `collectives` once and returns what it saw; the table of
expected values follows from the rank and the number of ranks. Rank `r`
holds `x = [0, 1, 2] + 10 r`. Failures of a rank end all ranks and the
controller raises them.

Each rank starts a fresh process (8–24 s on a CPU, mostly imports), so
the normal suite runs NumPy and torch; the other backends and the
launcher run with `--slow`.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
from backend_registry import BACKEND_PARAMS, DL_BACKEND_PARAMS

from parallel_cases import gpus
from parallel_ranks import collectives, collectives_on_both, crashes_on_rank_1, fails_on_rank_1, sleeps

from qewton.backends.parallel import _BLOCK, _PORTS, _launched, _visible_gpu, reserved_ports, run_on_ranks
from qewton.config import dtypes as qd
from qewton.config.devices import cpu, cuda

def _slow_beyond_torch(params: list) -> list:
    """`params` of backends, those other than NumPy and torch marked slow."""
    return [
        param if param.id in ("NumPyBackend", "TorchBackend")
        else pytest.param(*param.values, id=param.id, marks=(*param.marks, pytest.mark.slow))
        for param in params
    ]


@pytest.fixture
def ports():
    """The first of two reserved ports, for ranks started by a launcher."""
    with reserved_ports(2) as first:
        yield first


#: backend -> the numbers of ranks it runs with; NumPy runs in one process.
WORLDS = {"NumPyBackend": [1], "TorchBackend": [2, 4], "JaxBackend": [2, 4], "TensorflowBackend": [2, 4]}


def _expected(rank: int, world: int) -> dict:
    xs = [np.arange(3) + 10.0 * r for r in range(world)]
    return {
        "rank": rank,
        "world": world,
        "sum": sum(xs),
        "max": xs[-1],
        "min": xs[0],
        "gather": np.concatenate(xs),
        "gather_axis_1": np.concatenate([np.full((2, 1), float(r)) for r in range(world)], axis=1),
        "from_first": xs[0],
        "from_last": xs[-1],
    }


def _check(seen: dict, expected: dict) -> None:
    assert seen.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_allclose(seen[key], value, err_msg=key)


@pytest.mark.parametrize("backend", _slow_beyond_torch(BACKEND_PARAMS))
def test_ranks_started_by_a_controller_communicate(backend):
    for world in WORLDS[backend.__name__]:
        results = run_on_ranks(collectives, [cpu] * world, backend, args=(backend,), timeout=300)
        for rank, seen in enumerate(results):
            _check(seen, _expected(rank, world))


@pytest.mark.slow
@pytest.mark.skipif(gpus() < 2, reason="needs 2 GPUs")
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_ranks_on_gpus_communicate_values_on_the_gpu_and_on_the_host(backend):
    """NCCL between the GPUs; values on the host of a rank on a GPU too
    (e.g. metrics)."""
    results = run_on_ranks(collectives_on_both, [cuda(0), cuda(1)], backend, args=(backend,), timeout=600)
    for rank, (on_gpu, on_host, gpu_result) in enumerate(results):
        _check(on_gpu, _expected(rank, 2))
        _check(on_host, _expected(rank, 2))
        assert gpu_result == "cuda:0"


def test_numpy_runs_in_one_process_only():
    from qewton.backends.numpy.base import NumPyBackend

    with pytest.raises(ValueError, match="one process only"):
        run_on_ranks(collectives, [cpu, cpu], NumPyBackend, args=(NumPyBackend,), timeout=120)


def test_one_process_is_a_world_of_one():
    """Without `start` (the calling process itself)."""
    from backend_registry import BACKENDS

    for backend in BACKENDS:
        _check(collectives(backend), _expected(0, 1))


# region: failures


@pytest.mark.parametrize("backend", _slow_beyond_torch(DL_BACKEND_PARAMS))
def test_a_rank_raising_while_another_waits_in_a_collective_ends_all_ranks(backend):
    start = time.monotonic()
    with pytest.raises(ValueError, match="rank 1 failed") as raised:
        run_on_ranks(fails_on_rank_1, [cpu, cpu], backend, args=(backend,), timeout=120)
    assert "Rank 1:" in str(raised.value.__cause__)
    assert time.monotonic() - start < 100


#: How a rank fails -> what the controller raises. Ending the ranks does not
#: depend on the backend.
FAILURES = {
    "crashes": (crashes_on_rank_1, None, RuntimeError, "Rank 1 ended with exit code 3"),
    "too_slow": (sleeps, 5, TimeoutError, "longer than 5"),
}


@pytest.mark.parametrize("failure", list(FAILURES))
def test_a_failing_rank_ends_all_ranks(failure):
    from qewton.backends.torch.base import TorchBackend

    function, timeout, error, message = FAILURES[failure]
    start = time.monotonic()
    with pytest.raises(error, match=message):
        run_on_ranks(function, [cpu, cpu], TorchBackend, args=(TorchBackend,), timeout=timeout or 120)
    assert time.monotonic() - start < 100


CONTROLLER = textwrap.dedent(
    """
    import sys
    from parallel_ranks import sleeps_after_writing_its_pid
    from qewton.backends.parallel import run_on_ranks
    from qewton.backends.torch.base import TorchBackend
    from qewton.config.devices import cpu

    run_on_ranks(sleeps_after_writing_its_pid, [cpu, cpu], TorchBackend, args=(TorchBackend, sys.argv[1]))
    """
)


def test_no_rank_outlives_a_controller_that_is_killed(tmp_path):
    here = os.path.dirname(__file__)
    controller = subprocess.Popen(
        [sys.executable, "-c", CONTROLLER, str(tmp_path)],
        env=dict(os.environ, PYTHONPATH=os.pathsep.join([here, os.environ.get("PYTHONPATH", "")])),
    )
    try:
        files = [tmp_path / f"rank{rank}" for rank in range(2)]
        deadline = time.monotonic() + 200
        while not all(file.exists() and file.read_text() for file in files):
            assert time.monotonic() < deadline and controller.poll() is None
            time.sleep(0.5)
        pids = [int(file.read_text()) for file in files]
        controller.terminate()
        controller.wait(timeout=60)
        deadline = time.monotonic() + 30
        while any(_alive(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.5)
        assert not any(_alive(pid) for pid in pids)
    finally:
        controller.kill()


UNGUARDED = textwrap.dedent(
    """
    from qewton.backends.parallel import run_on_ranks
    from qewton.backends.torch.base import TorchBackend
    from qewton.config.devices import cpu

    # no `if __name__ == "__main__"`: each rank runs this script again while
    # it starts and ends before it reads its payload (more than a pipe holds)
    run_on_ranks(print, [cpu, cpu], TorchBackend, args=(b"x" * 10_000_000,))
    """
)


def test_a_rank_that_ends_while_it_starts_is_reported(tmp_path):
    script = tmp_path / "unguarded.py"
    script.write_text(UNGUARDED)
    run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    assert run.returncode != 0
    assert "without a result" in run.stderr


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# endregion

# region: started by a launcher

#: Environment of a launcher -> (rank, world, rank on its machine, coordinator).
LAUNCHERS = {
    "torchrun": ({"RANK": "3", "WORLD_SIZE": "4", "LOCAL_RANK": "1", "MASTER_ADDR": "node0", "MASTER_PORT": "1234"},
                 (3, 4, 1, "node0:1234")),
    "slurm": ({"SLURM_PROCID": "2", "SLURM_NTASKS": "4", "SLURM_LOCALID": "2"}, (2, 4, 2, "127.0.0.1:29500")),
    "open_mpi": ({"OMPI_COMM_WORLD_RANK": "1", "OMPI_COMM_WORLD_SIZE": "2", "OMPI_COMM_WORLD_LOCAL_RANK": "1"},
                 (1, 2, 1, "127.0.0.1:29500")),
    "mpich": ({"PMI_RANK": "1", "PMI_SIZE": "2"}, (1, 2, 0, "127.0.0.1:29500")),
    "none": ({"HOME": "/home"}, None),
}


@pytest.mark.parametrize("launcher", list(LAUNCHERS))
def test_a_launcher_is_read_from_the_environment(launcher):
    environment, expected = LAUNCHERS[launcher]
    assert _launched(environment) == expected


#: (local rank, CUDA_VISIBLE_DEVICES left by the launcher) -> the rank's.
VISIBLE = {
    "all_gpus": ((1, None), "1"),
    "several": ((1, "4,5,6"), "5"),
    "chosen_by_the_launcher": ((1, "6"), "6"),
    "none": ((1, ""), ""),
}


@pytest.mark.parametrize("case", list(VISIBLE))
def test_a_rank_keeps_only_its_own_gpu_visible(case):
    (local_rank, visible), expected = VISIBLE[case]
    assert _visible_gpu(local_rank, visible) == expected


LAUNCHED = textwrap.dedent(
    """
    import sys
    import numpy as np
    from backend_registry import DL_BACKENDS
    from qewton.backends.parallel import start
    from qewton.config import dtypes as qd

    backend = next(b for b in DL_BACKENDS if b.__name__ == sys.argv[1])
    start(backend)
    x = backend.build_tensor(np.ones(2) * (backend.parallel.rank() + 1), qd.Float32)
    print(backend.parallel.rank(), backend.parallel.world(), backend.to_numpy(backend.parallel.all_reduce(x)).tolist())
    backend.parallel.stop()
    """
)


@pytest.mark.slow
@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
def test_ranks_started_by_a_launcher_communicate(backend, ports):
    port = str(ports)
    tests = os.path.dirname(os.path.dirname(__file__))
    ranks = [
        subprocess.Popen(
            [sys.executable, "-c", LAUNCHED, backend.__name__],
            env=dict(os.environ, RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), MASTER_PORT=port,
                     CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join([tests, os.environ.get("PYTHONPATH", "")]),
                     TF_CPP_MIN_LOG_LEVEL="3"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for rank in range(2)
    ]
    outputs = [process.communicate(timeout=300) for process in ranks]
    for rank, (process, (out, err)) in enumerate(zip(ranks, outputs)):
        assert process.returncode == 0, err[-2000:]
        assert out.strip().splitlines()[-1] == f"{rank} 2 [3.0, 3.0]"


#: A rank that waits in a collective while the other rank's process ended,
#: started by a launcher (no controller ends it).
LOST_PEER = textwrap.dedent(
    """
    import os, sys
    import numpy as np
    from backend_registry import DL_BACKENDS
    from qewton.backends.parallel import start
    from qewton.config import dtypes as qd

    backend = next(b for b in DL_BACKENDS if b.__name__ == sys.argv[1])
    start(backend)
    x = backend.build_tensor(np.ones(2), qd.Float32)
    backend.to_numpy(backend.parallel.all_reduce(x))
    if backend.parallel.rank() == 1:
        os._exit(3)
    try:
        backend.to_numpy(backend.parallel.all_reduce(x))
        print("returned")
    except Exception as error:
        print("raised", type(error).__name__)
    """
)

#: backend -> how the waiting rank ends when its peer is gone, with the reason.
ENDS_WITHOUT_PEER = {
    # gloo: the connection to the peer is reset (NCCL: the timeout of `start`)
    "TorchBackend": "raised RuntimeError",
    # the collective is aborted by the error the peer's task reported
    "TensorflowBackend": "raised UnavailableError",
    # the coordination service misses the peer and ends the process
    "JaxBackend": None,
}


@pytest.mark.slow
@pytest.mark.parametrize("backend", _slow_beyond_torch(DL_BACKEND_PARAMS))
def test_a_rank_whose_peer_is_gone_does_not_wait_forever(backend, ports):
    port = str(ports)
    tests = os.path.dirname(os.path.dirname(__file__))
    ranks = [
        subprocess.Popen(
            [sys.executable, "-c", LOST_PEER, backend.__name__],
            env=dict(os.environ, RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank), MASTER_PORT=port,
                     CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join([tests, os.environ.get("PYTHONPATH", "")]),
                     TF_CPP_MIN_LOG_LEVEL="3"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for rank in range(2)
    ]
    try:
        out, err = ranks[0].communicate(timeout=400)
    finally:
        for process in ranks:
            process.kill()
            process.wait()
    expected = ENDS_WITHOUT_PEER[backend.__name__]
    if expected is None:
        assert ranks[0].returncode != 0, out
    else:
        assert out.strip().splitlines()[-1] == expected, err[-2000:]


# endregion


# region: ports

#: A process that reserves ports as a controller, says which and waits.
RESERVES = textwrap.dedent(
    """
    import sys
    from qewton.backends.parallel import reserved_ports

    with reserved_ports(int(sys.argv[1])) as first:
        print(first, flush=True)
        sys.stdin.read()
    """
)


def _reserving(count: int) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", RESERVES, str(count)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )


def _binds(port: int) -> bool:
    with socket.socket() as probe:
        try:
            probe.bind(("", port))
        except OSError:
            return False
        return True


def test_ports_reserved_at_the_same_time_do_not_overlap():
    counts = [1, 2, 4, _BLOCK - 1] * 2
    processes = [_reserving(count) for count in counts]
    try:
        blocks = [range(first, first + count) for first, count in zip((int(p.stdout.readline()) for p in processes), counts)]
        with reserved_ports(4) as own:
            blocks.append(range(own, own + 4))
            taken = [port for block in blocks for port in block]
            assert len(taken) == len(set(taken))
            assert all(port in _PORTS for port in taken)
            assert all(_binds(port) for port in taken)  # left for the ranks to open
    finally:
        for process in processes:
            process.kill()
            process.wait()


@pytest.mark.parametrize("ends", ["returns", "is killed"])
def test_ports_are_free_again_once_their_process_ended(ends):
    process = _reserving(2)
    guard = int(process.stdout.readline()) - 1
    try:
        assert not _binds(guard)
        process.kill() if ends == "is killed" else process.stdin.close()
    finally:
        if ends == "is killed":
            process.kill()
        process.wait(timeout=60)
    assert _binds(guard)


def test_a_block_with_a_port_in_use_is_left_out(monkeypatch):
    with reserved_ports(1) as first:
        block = first - 1
    monkeypatch.setattr("qewton.backends.parallel._PORTS", range(block, block + _BLOCK))
    with socket.socket() as other:
        other.bind(("", block + 2))
        with reserved_ports(1) as first:
            assert first == block + 1
        with pytest.raises(RuntimeError, match="consecutive ports are free"), reserved_ports(2):
            pass


def test_more_ports_than_a_block_has_raise():
    with pytest.raises(ValueError, match="At most"), reserved_ports(_BLOCK):
        pass


# endregion
