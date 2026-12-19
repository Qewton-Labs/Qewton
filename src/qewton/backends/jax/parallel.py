import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils

from qewton.backends.parallel import ParallelBackend, ReduceOp

_OPS = {"sum": np.sum, "max": np.max, "min": np.min}


class JaxParallelBackend(ParallelBackend[jax.Array]):
    """`jax.distributed`: every process holds its local devices of one
    global set. The collectives here run eagerly through the host; inside
    a compiled step the ranks communicate by `shard_map` collectives."""

    @staticmethod
    def start(rank: int, world: int, coordinator: str) -> None:
        # collectives between CPUs (no effect on GPUs, which use NCCL)
        jax.config.update("jax_cpu_collectives_implementation", "gloo")
        jax.distributed.initialize(coordinator, num_processes=world, process_id=rank)

    @staticmethod
    def stop() -> None:
        if jax.distributed.is_initialized():
            jax.distributed.shutdown()

    @staticmethod
    def rank() -> int:
        return jax.process_index() if jax.distributed.is_initialized() else 0

    @staticmethod
    def world() -> int:
        return jax.process_count() if jax.distributed.is_initialized() else 1

    @staticmethod
    def all_reduce(x: jax.Array, op: ReduceOp = "sum") -> jax.Array:
        if not jax.distributed.is_initialized():
            return x
        stacked = multihost_utils.process_allgather(x, tiled=False)
        return jnp.asarray(_OPS[op](stacked, axis=0), dtype=x.dtype)

    @staticmethod
    def all_gather(x: jax.Array, axis: int = 0) -> jax.Array:
        if not jax.distributed.is_initialized():
            return x
        stacked = multihost_utils.process_allgather(x, tiled=False)
        return jnp.asarray(np.concatenate(list(stacked), axis=axis), dtype=x.dtype)

    @staticmethod
    def broadcast(x: jax.Array, root: int = 0) -> jax.Array:
        if not jax.distributed.is_initialized():
            return x
        return jnp.asarray(multihost_utils.broadcast_one_to_all(x, is_source=jax.process_index() == root))
