from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from qewton.backends.parallel import ParallelBackend, ReduceOp

_OPS = {"sum": np.sum, "max": np.max, "min": np.min}
_TRACED_OPS = {"sum": jax.lax.psum, "max": jax.lax.pmax, "min": jax.lax.pmin}

#: The axis of the ranks inside a function compiled over them (`OverRanks`).
_RANKS = "ranks"


@jax.tree_util.register_pytree_node_class
class _Scalar:
    """A scalar of a rank on its way into or out of a function over the
    ranks, as an array of one element: the arrays over the ranks join the
    ranks' values along their first axis, which a scalar lacks. Part of the
    tree's structure, so the compiled function knows it."""

    def __init__(self, value):
        self.value = value

    def tree_flatten(self):
        return (self.value,), None

    @classmethod
    def tree_unflatten(cls, _, children):
        return cls(*children)


def _is_scalar(node) -> bool:
    return isinstance(node, _Scalar)


class OverRanks:
    """A function of the values of this rank that runs, compiled, in
    `shard_map` over one device of every rank: the collectives of
    `JaxParallelBackend` inside it communicate between the ranks (`psum`).
    Every value it gets or returns is this rank's own; on the way it is the
    rank's block of an array over all ranks, joined along the first axis,
    so the rank's buffer is its block and nothing is copied (data sets are
    arguments of every step). A value it returned (parameters, optimizer
    state) goes back in as the array it came from: joining costs host
    time per value, more than a small step takes.

    Args:
        function: The function.
        static_argnums: Its arguments that are no arrays (passed as they
            are), as for `jax.jit`.
    """

    def __init__(self, function: Callable, static_argnums: int | Sequence[int] = ()) -> None:
        self._function = function
        self._static = frozenset((static_argnums,) if isinstance(static_argnums, int) else static_argnums)
        devices = sorted(jax.devices(), key=lambda device: device.process_index)
        self._mesh = Mesh(np.array(devices), (_RANKS,))
        self._sharding = NamedSharding(self._mesh, PartitionSpec(_RANKS))
        #: id of a value of this rank returned last -> (the value, its node over the ranks)
        self._returned: dict[int, tuple] = {}

    def __call__(self, *args):
        """The function in `shard_map` (to be traced by `jax.jit` with the
        same static arguments), on arguments made by `over_ranks`."""
        varying = [arg for index, arg in enumerate(args) if index not in self._static]

        def blockwise(*blocks):
            own = iter(jax.tree.map(lambda node: node.value[0] if _is_scalar(node) else node, blocks,
                                    is_leaf=_is_scalar))
            whole = [arg if index in self._static else next(own) for index, arg in enumerate(args)]
            return jax.tree.map(lambda value: _Scalar(value[None]) if jnp.ndim(value) == 0 else value,
                                self._function(*whole))

        specs = tuple(PartitionSpec(_RANKS) for _ in varying)
        # unchecked: values made inside (e.g. the cotangents of derivatives
        # in the plan) do not carry the type of values varying over the ranks
        return jax.shard_map(
            blockwise, mesh=self._mesh, in_specs=specs, out_specs=PartitionSpec(_RANKS), check_vma=False
        )(*varying)

    def over_ranks(self, args: tuple) -> tuple:
        """`args` as arguments of the function over the ranks: each array
        (and number) the block of this rank of an array over all ranks."""
        world = len(self._mesh.devices)
        local = self._mesh.local_devices[0]

        def joined(value):
            returned = self._returned.get(id(value))
            if returned is not None and returned[0] is value:
                return returned[1]
            value = jax.device_put(jnp.asarray(value), local)
            if value.ndim == 0:
                return _Scalar(joined(value[None]))
            shape = (world * value.shape[0], *value.shape[1:])
            return jax.make_array_from_single_device_arrays(shape, self._sharding, [value])

        return tuple(arg if index in self._static else jax.tree.map(joined, arg) for index, arg in enumerate(args))

    def own(self, results):
        """This rank's values of `results` of the function over the ranks."""
        returned: dict[int, tuple] = {}

        def own(node):
            value = node.value.addressable_data(0)[0] if _is_scalar(node) else node.addressable_data(0)
            returned[id(value)] = (value, node)
            return value

        mine = jax.tree.map(own, results, is_leaf=_is_scalar)
        self._returned = returned
        return mine


class JaxParallelBackend(ParallelBackend[jax.Array]):
    """`jax.distributed`: every process holds its local devices of one
    global set. The collectives run eagerly through the host; inside a
    function compiled over the ranks (`OverRanks`, every `JaxProgram` of a
    rank) they are `shard_map` collectives."""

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
        if isinstance(x, jax.core.Tracer):  # inside a function over the ranks
            return _TRACED_OPS[op](x, _RANKS)
        stacked = multihost_utils.process_allgather(x, tiled=False)
        return jnp.asarray(_OPS[op](stacked, axis=0), dtype=x.dtype)

    @staticmethod
    def all_gather(x: jax.Array, axis: int = 0) -> jax.Array:
        if not jax.distributed.is_initialized():
            return x
        if isinstance(x, jax.core.Tracer):
            return jax.lax.all_gather(x, _RANKS, axis=axis, tiled=True)
        stacked = multihost_utils.process_allgather(x, tiled=False)
        return jnp.asarray(np.concatenate(list(stacked), axis=axis), dtype=x.dtype)

    @staticmethod
    def broadcast(x: jax.Array, root: int = 0) -> jax.Array:
        if not jax.distributed.is_initialized():
            return x
        if isinstance(x, jax.core.Tracer):
            return jax.lax.all_gather(x, _RANKS)[root]
        return jnp.asarray(multihost_utils.broadcast_one_to_all(x, is_source=jax.process_index() == root))
