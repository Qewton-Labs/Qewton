import tensorflow as tf

from qewton.backends.parallel import ParallelBackend, ReduceOp

#: The strategy of the parallel run of this process (one per process, created
#: by `start` before TensorFlow computes anything).
_strategy: tf.distribute.MultiWorkerMirroredStrategy | None = None


def _in_replica() -> bool:
    """Whether this runs in the rank's replica (see `in_replica`)."""
    context = tf.distribute.get_replica_context()
    return context is not None and context.strategy is _strategy


def _collective(collect, x: tf.Tensor) -> tf.Tensor:
    """The result of `collect(replica_context, x)`: in the replica, or run
    in it. TensorFlow's collectives take no complex values: a complex `x`
    goes as its real and imaginary parts along a new last axis (the
    collectives used are linear or move values)."""
    assert _strategy is not None
    if x.dtype.is_complex:
        parts = _collective(collect, tf.stack([tf.math.real(x), tf.math.imag(x)], axis=-1))
        return tf.complex(parts[..., 0], parts[..., 1])
    if _in_replica():
        return collect(tf.distribute.get_replica_context(), x)
    result = _strategy.run(lambda: collect(tf.distribute.get_replica_context(), x))
    return _strategy.experimental_local_results(result)[0]


def _gathered(x: tf.Tensor) -> tf.Tensor:
    """`x` of every rank stacked along a new first axis."""
    return _collective(lambda context, value: context.all_gather(value[None], axis=0), x)


def in_replica(function):
    """`function` run in this rank's replica of the strategy
    (`strategy.run`): the collectives inside it, also inside `tf.function`,
    communicate between the ranks. Without ranks, `function` itself."""
    if _strategy is None:
        return function

    def replicated(*args):
        results = _strategy.run(function, args=args)
        return tf.nest.map_structure(lambda value: _strategy.experimental_local_results(value)[0], results)

    return replicated


class TensorflowParallelBackend(ParallelBackend[tf.Tensor]):
    """`MultiWorkerMirroredStrategy` with one worker per process: NCCL between
    GPUs, ring collectives between CPUs. Worker `i` listens at the
    coordinator's port plus `i`."""

    @staticmethod
    def start(rank: int, world: int, coordinator: str) -> None:
        global _strategy
        host, port = coordinator.rsplit(":", 1)
        cluster = tf.train.ClusterSpec({"worker": [f"{host}:{int(port) + i}" for i in range(world)]})
        on_gpu = bool(tf.config.list_physical_devices("GPU"))
        resolver = tf.distribute.cluster_resolver.SimpleClusterResolver(
            # the rank's replica runs on its GPU (the resolver counts none unless told)
            cluster, task_type="worker", task_id=rank, rpc_layer="grpc", num_accelerators={"GPU": 1} if on_gpu else {}
        )
        implementation = tf.distribute.experimental.CommunicationImplementation
        _strategy = tf.distribute.MultiWorkerMirroredStrategy(
            cluster_resolver=resolver,
            communication_options=tf.distribute.experimental.CommunicationOptions(
                implementation=implementation.NCCL if on_gpu else implementation.RING
            ),
        )

    @staticmethod
    def stop() -> None:
        global _strategy
        _strategy = None  # the workers' servers end with their processes

    @staticmethod
    def rank() -> int:
        return 0 if _strategy is None else _strategy.cluster_resolver.task_id

    @staticmethod
    def world() -> int:
        return 1 if _strategy is None else _strategy.num_replicas_in_sync

    @staticmethod
    def all_reduce(x: tf.Tensor, op: ReduceOp = "sum") -> tf.Tensor:
        if _strategy is None:
            return x
        if op == "sum":
            return _collective(lambda context, value: context.all_reduce("sum", value), x)
        reduce = tf.reduce_max if op == "max" else tf.reduce_min
        return reduce(_gathered(x), axis=0)

    @staticmethod
    def all_gather(x: tf.Tensor, axis: int = 0) -> tf.Tensor:
        if _strategy is None:
            return x
        axis = axis % len(x.shape)  # the parts of a complex value add a last axis
        return _collective(lambda context, value: context.all_gather(value, axis=axis), x)

    @staticmethod
    def broadcast(x: tf.Tensor, root: int = 0) -> tf.Tensor:
        if _strategy is None:
            return x
        return _gathered(x)[root]
