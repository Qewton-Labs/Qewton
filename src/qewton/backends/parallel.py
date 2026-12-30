"""Processes of a parallel run: one process per device, each a *rank* of a
*world*. The backends communicate with their own libraries; this module
starts the processes the same way for all of them."""

from __future__ import annotations

import multiprocessing as mp
import multiprocessing.connection
import os
import pickle
import queue
import random
import socket
import threading
import time
import traceback
from abc import abstractmethod
from contextlib import contextmanager
from enum import Enum
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from qewton.backends.base import Backend, TensorType
from qewton.backends.profile import Component, Scope
from qewton.config.devices import CPU, DataParallel, Device

if TYPE_CHECKING:
    from qewton.backends.base import ComputingBackend

#: How `ParallelBackend.all_reduce` combines the values of the ranks.
ReduceOp = Literal["sum", "max", "min"]


class ParallelBackend(Backend[TensorType], protocol=True):
    """The ranks of a parallel run, as the backend's library runs them.

    Without `start`, the process is the only rank of a world of 1: `rank` is
    0, `world` is 1 and the collectives return their input. A process
    computes only on its own device; `start` is called before it computes
    anything (JAX and TensorFlow set up their runtime then).
    """

    @staticmethod
    @abstractmethod
    def start(rank: int, world: int, coordinator: str) -> None:
        """Starts the library's runtime of a parallel run in this process.

        Args:
            rank: This process's number in the world, from 0.
            world: The number of processes.
            coordinator: `host:port` where rank 0 waits for the others;
                a backend may use the ports after it too, one per rank
                (TensorFlow's workers).
        """

    @staticmethod
    @abstractmethod
    def stop() -> None:
        """Ends the runtime `start` started; nothing without it."""

    @staticmethod
    @abstractmethod
    def rank() -> int:
        """This process's number in the world (0 without `start`)."""

    @staticmethod
    @abstractmethod
    def world() -> int:
        """The number of processes (1 without `start`)."""

    @staticmethod
    @abstractmethod
    def all_reduce(x: TensorType, op: ReduceOp = "sum") -> TensorType:
        """`x` of every rank combined element-wise by `op`, on every rank."""

    @staticmethod
    @abstractmethod
    def all_gather(x: TensorType, axis: int = 0) -> TensorType:
        """`x` of every rank concatenated along `axis` in the order of the
        ranks, on every rank. `x` has the same shape on every rank."""

    @staticmethod
    @abstractmethod
    def broadcast(x: TensorType, root: int = 0) -> TensorType:
        """`x` of rank `root`, on every rank."""


class Combination(Enum):
    """How the results of a reduction over the parts of a divided dim
    combine to its result over the whole dim; declared by the reduction
    (`ReductionNode.combination`).

    SUM
        The sum of the parts' results.
    MEAN
        The mean of the parts' results weighted by the sizes of the parts:
        the mean over the whole dim, also for parts of unequal size.
    """

    SUM = "sum"
    MEAN = "mean"

    def combine(self, local: TensorType, backend: type[ComputingBackend], count: int) -> TensorType:
        """The result over all ranks from this rank's result `local`, over
        `count` elements of the divided dim.

        Its derivative to `local` is the derivative of the whole result to
        this rank's part times the number of ranks, without communicating:
        the training step averages the gradients of the ranks, so every part
        counts once, and terms that every rank computes alike (a
        regularizer) count once too. A mean sends the counts with its
        values (one collective): the whole number of elements weights the
        parts.
        """
        world = backend.parallel.world()
        if world == 1:
            return local
        constant, math = backend.grad.constant, backend.math
        if self is Combination.SUM:
            with backend.profile.scope(Scope(Component.COMMUNICATION)):
                whole = backend.parallel.all_reduce(constant(local))
            weighted = local * world
            return weighted + constant(whole - weighted)
        flat = math.reshape(constant(local) * count, (-1,))
        with backend.profile.scope(Scope(Component.COMMUNICATION)):
            total = constant(backend.parallel.all_reduce(math.concatenate([flat, math.full_like(flat[:1], count)])))
        whole = math.reshape(total[:-1], math.shape(local)) / total[-1]
        weighted = local * (count * world / total[-1])
        return weighted + constant(whole - weighted)


def gathered(backend: type[ComputingBackend], value: Any) -> list[Any]:
    """`value` (any picklable object) of every rank, rank 0 first; every
    rank calls it. For results after a run (e.g. measurements), not inside
    one: it pickles and goes through the host."""
    from qewton.config import dtypes as qd

    world = backend.parallel.world()
    if world == 1:
        return [value]
    data = np.frombuffer(pickle.dumps(value), dtype=np.uint8)
    sizes = backend.parallel.all_gather(backend.build_tensor(np.asarray([data.size], dtype=np.int64), qd.Int64))
    sizes = backend.to_numpy(sizes)
    padded = np.zeros(int(sizes.max()), dtype=np.int32)
    padded[: data.size] = data
    every = backend.to_numpy(backend.parallel.all_gather(backend.build_tensor(padded, qd.Int32))).reshape(world, -1)
    return [pickle.loads(row[:size].astype(np.uint8).tobytes()) for row, size in zip(every, sizes)]


def check_ranks(backend: type[ComputingBackend], placement: Device | DataParallel) -> None:
    """Raise a `ValueError` unless as many ranks run as `placement` has
    devices."""
    if backend.parallel.world() != placement.world:
        raise ValueError(
            f"The computation is placed over {placement.world} devices but runs on "
            f"{backend.parallel.world()} ranks; run it on ranks (`run_on_ranks` or a launcher)."
        )


def agreed(backend: type[ComputingBackend], value: int) -> int:
    """`value` (an integer, e.g. a seed) of rank 0, on every rank."""
    from qewton.config import dtypes as qd

    if backend.parallel.world() == 1:
        return value
    sent = backend.build_tensor(np.asarray([value], dtype=np.int64), qd.Int64)
    return int(backend.to_numpy(backend.parallel.broadcast(sent, 0))[0])


# region: started by a launcher

#: Environment variables of launchers: (rank, world, rank on its machine).
_LAUNCHERS = (
    ("RANK", "WORLD_SIZE", "LOCAL_RANK"),  # torchrun
    ("SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID"),
    ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_RANK"),
    ("PMI_RANK", "PMI_SIZE", "MPI_LOCALRANKID"),  # MPICH, Intel MPI
)


def _launched(environment: Mapping[str, str]) -> tuple[int, int, int, str] | None:
    """(rank, world, rank on its machine, coordinator) of a process started by
    a launcher, from its `environment`; None without one. The coordinator is
    `MASTER_ADDR:MASTER_PORT`, by default `127.0.0.1:29500` (one machine)."""
    for rank, world, local in _LAUNCHERS:
        if rank in environment and world in environment:
            coordinator = f"{environment.get('MASTER_ADDR', '127.0.0.1')}:{environment.get('MASTER_PORT', '29500')}"
            return int(environment[rank]), int(environment[world]), int(environment.get(local, 0)), coordinator
    return None


def _visible_gpu(local_rank: int, visible: str | None) -> str:
    """`CUDA_VISIBLE_DEVICES` of the rank `local_rank` of its machine, where
    `visible` lists the GPUs the launcher left visible: the rank's own one
    of several, or the one the launcher chose."""
    if visible is None:
        return str(local_rank)
    gpus = [gpu for gpu in visible.split(",") if gpu]
    return visible if len(gpus) <= 1 else gpus[local_rank]


def start(backend: type[ComputingBackend]) -> None:
    """Starts this process as a rank of a world a launcher started
    (`torchrun`, `srun`, `mpirun`, `mpiexec`): every process runs the same
    script and calls `start` before it computes anything. The rank keeps
    only its own GPU of its machine visible, so its device is `cuda(0)`.

    Args:
        backend: The backend that communicates between the ranks.

    Raises:
        RuntimeError: Without a launcher's environment.
    """
    launched = _launched(os.environ)
    if launched is None:
        names = ", ".join(f"{rank}/{world}" for rank, world, _ in _LAUNCHERS)
        raise RuntimeError(f"No launcher found: none of the environment variables {names} is set.")
    rank, world, local_rank, coordinator = launched
    os.environ["CUDA_VISIBLE_DEVICES"] = _visible_gpu(local_rank, os.environ.get("CUDA_VISIBLE_DEVICES"))
    backend.parallel.start(rank, world, coordinator)


# endregion

# region: started by a controller


def _dumps(value: Any) -> bytes:
    """`value` as bytes for a fresh process: with cloudpickle if installed,
    so that functions defined in a notebook or `__main__` arrive too."""
    try:
        import cloudpickle
    except ImportError:
        return pickle.dumps(value)
    return cloudpickle.dumps(value)


class _RemoteTraceback(Exception):
    """The traceback of an error raised in a rank, as the cause of the error
    the controller raises."""

    def __init__(self, text: str):
        super().__init__(text)

    def __str__(self) -> str:
        return self.args[0]


def _rank(backend, receiver, rank: int, world: int, coordinator: str, gpu: str, results) -> None:
    """The process of `rank`: receives the pickled function and arguments
    from `receiver`, starts the runtime of `backend`, runs the function and
    reports to `results` (rank, error, value). The payload is unpickled
    after the start: its values may be values of the backend, and JAX
    starts its runtime only before its first value. The rank ends when the
    controller does, also when it is killed."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    threading.Thread(target=_end_with, args=(mp.parent_process(),), daemon=True).start()
    try:
        payload = receiver.recv_bytes()
        receiver.close()
        backend.parallel.start(rank, world, coordinator)
        results.put((rank, None, _dumps(_called(payload))))
    except BaseException as error:  # reported to the controller, which raises it
        text = traceback.format_exc()
        try:
            pickle.dumps(error)
        except Exception:
            error = RuntimeError(f"{type(error).__name__}: {error}")
        results.put((rank, (error, text), None))
        return  # the controller ends the ranks; stopping would wait for the others
    backend.parallel.stop()


def _send(sender, payload: bytes) -> None:
    """Sends `payload` through `sender` and closes it; a rank that ended
    before reading it is reported by the controller's watch of the ranks."""
    try:
        sender.send_bytes(payload)
    except OSError:
        pass
    finally:
        sender.close()


def _called(payload: bytes) -> Any:
    """What the function of `payload` returns for its arguments. Nothing of
    them outlives the call, so the rank can stop its runtime (torch's NCCL
    waits for the CUDA graphs a trainer recorded)."""
    function, args = pickle.loads(payload)
    return function(*args)


def _end_with(controller) -> None:
    """Ends this process once `controller`, its parent, has ended."""
    mp.connection.wait([controller.sentinel])
    os._exit(1)


#: The ports ranks listen on, below those systems give to programs that ask
#: for any port (from 32768 on Linux), in blocks of `_BLOCK`.
_PORTS = range(20000, 32000)
_BLOCK = 120


@contextmanager
def reserved_ports(count: int) -> Iterator[int]:
    """The first of `count` consecutive free ports of this machine, which no
    other call gets, in any process, until the context ends.

    The ports themselves are left closed, for the ranks to open. Reserved is
    their block, by holding its first port open; the system closes it if the
    process ends.

    Raises:
        ValueError: If a block has fewer than `count` ports.
        RuntimeError: If no block is free.
    """
    if count >= _BLOCK:
        raise ValueError(f"At most {_BLOCK - 1} ports can be reserved at once, not {count}.")
    blocks = list(_PORTS[::_BLOCK])
    random.SystemRandom().shuffle(blocks)  # leaves the seeds of the caller alone
    for block in blocks:
        with socket.socket() as guard:
            if _opens(guard, block) and all(_is_free(port) for port in range(block + 1, block + 1 + count)):
                yield block + 1
                return
    raise RuntimeError(f"No {count} consecutive ports are free between {_PORTS.start} and {_PORTS.stop}.")


def _opens(opened: socket.socket, port: int) -> bool:
    """Opens `port` on all addresses of the machine, as ranks do; whether it
    was free."""
    try:
        opened.bind(("", port))
    except OSError:
        return False
    return True


def _is_free(port: int) -> bool:
    with socket.socket() as probe:
        return _opens(probe, port)


def run_on_ranks(
    function: Callable[..., Any],
    devices: Sequence[Device],
    backend: type[ComputingBackend],
    args: tuple = (),
    timeout: float | None = None,
) -> list[Any]:
    """Runs `function(*args)` in one fresh process per device, the ranks of
    a world on this machine; the calling process stays in control and gets
    what each rank returns.

    Each rank starts the runtime of `backend` (`ParallelBackend.start`),
    sees only its own GPU (its device is `cuda(0)`; no GPU for `cpu`) and
    stops the runtime after `function`. `function`, `args` and the results
    are pickled; functions defined in a notebook reach the ranks only with
    `cloudpickle` installed.

    Args:
        function: What every rank runs; it may ask `backend.parallel` for
            its rank.
        devices: The device of each rank, rank 0 first.
        backend: The backend that communicates between the ranks.
        args: The arguments of `function`, the same on every rank.
        timeout: Seconds after which the ranks are ended; no limit by
            default.

    Returns:
        list: The result of each rank, rank 0 first.

    Raises:
        Exception: The first error a rank raised (its traceback as cause);
            the other ranks are ended.
        RuntimeError: A rank ended without a result (e.g. it crashed).
        TimeoutError: The ranks took longer than `timeout`.
    """
    world = len(devices)
    gpus = ["" if isinstance(device, CPU) else str(device.index) for device in devices]
    payload = _dumps((function, args))
    with reserved_ports(world) as port:
        coordinator = f"127.0.0.1:{port}"
        context = mp.get_context("spawn")
        results = context.Queue()
        # the payload goes through a pipe of its own, not with the process: a
        # rank that ends before reading it then breaks the pipe, where the
        # start of a process would wait for it forever
        receivers, senders = zip(*(context.Pipe(duplex=False) for _ in range(world)))
        ranks = [
            context.Process(
                target=_rank, args=(backend, receivers[rank], rank, world, coordinator, gpus[rank], results), daemon=True
            )
            for rank in range(world)
        ]
        for process, receiver, sender in zip(ranks, receivers, senders):
            process.start()
            receiver.close()
            threading.Thread(target=_send, args=(sender, payload), daemon=True).start()
        deadline = None if timeout is None else time.monotonic() + timeout
        values: dict[int, Any] = {}
        try:
            while len(values) < world:
                try:
                    rank, error, value = results.get(timeout=0.2)
                except queue.Empty:
                    crash = _crash(ranks, values, (None,)) if results.empty() else None
                    if crash is not None:
                        raise crash
                    if deadline is not None and time.monotonic() > deadline:
                        raise TimeoutError(f"The ranks took longer than {timeout} s.")
                    continue
                if error is not None:
                    raised, text = error
                    cause = _RemoteTraceback(f"\n\nRank {rank}:\n{text}")
                    # a rank that lost a crashed rank raises too: the crash is the cause
                    crash = _crash(ranks, values, (None, 0))  # a rank that reported an error ends with 0
                    raise (raised if crash is None else crash) from cause
                values[rank] = pickle.loads(value)
        finally:
            _end(ranks, grace=10.0 if len(values) == world else 0.0)
    return [values[rank] for rank in range(world)]


def _crash(ranks: list, values: dict, running: tuple) -> RuntimeError | None:
    """The error of the first rank that ended without a result, with an
    exit code other than those of `running` (None: still running); None if
    none did."""
    for rank, process in enumerate(ranks):
        if process.exitcode not in running and rank not in values:
            return RuntimeError(f"Rank {rank} ended with exit code {process.exitcode} without a result.")
    return None


def _end(ranks: list, grace: float) -> None:
    """Waits `grace` seconds for the processes of `ranks` to end, then ends
    them."""
    deadline = time.monotonic() + grace
    for process in ranks:
        process.join(max(0.0, deadline - time.monotonic()))
    for process in ranks:
        if process.is_alive():
            process.terminate()
            process.join(5.0)
        if process.is_alive():
            process.kill()
            process.join()


# endregion
