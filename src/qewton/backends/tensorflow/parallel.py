import tensorflow as tf

from qewton.backends.parallel import ParallelBackend, ReduceOp

#: The strategy of the parallel run of this process (one per process, created
#: by `start` before TensorFlow computes anything).
_strategy: tf.distribute.MultiWorkerMirroredStrategy | None = None


def _gathered(x: tf.Tensor) -> tf.Tensor:
    """`x` of every rank stacked along a new first axis."""
    assert _strategy is not None
    stacked = _strategy.run(lambda: tf.distribute.get_replica_context().all_gather(x[None], axis=0))
    return _strategy.experimental_local_results(stacked)[0]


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
            summed = _strategy.run(lambda: tf.distribute.get_replica_context().all_reduce("sum", x))
            return _strategy.experimental_local_results(summed)[0]
        reduce = tf.reduce_max if op == "max" else tf.reduce_min
        return reduce(_gathered(x), axis=0)

    @staticmethod
    def all_gather(x: tf.Tensor, axis: int = 0) -> tf.Tensor:
        if _strategy is None:
            return x
        gathered = _strategy.run(lambda: tf.distribute.get_replica_context().all_gather(x, axis=axis))
        return _strategy.experimental_local_results(gathered)[0]

    @staticmethod
    def broadcast(x: tf.Tensor, root: int = 0) -> tf.Tensor:
        if _strategy is None:
            return x
        return _gathered(x)[root]
