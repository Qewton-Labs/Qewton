from concurrent.futures import Future, ThreadPoolExecutor

import tensorflow as tf

from qewton.backends.profile import Component, MemoryRecording, Scope
from qewton.backends.tensorflow.device import get_tf_device
from qewton.backends.tensorflow.profile import TensorflowProfileBackend
from qewton.backends.transfer import CompletedTransfer, Transfer, TransferBackend
from qewton.config.devices import Device
from qewton.config.dtypes import Int32, Int64


class ThreadTransfer(Transfer[tf.Tensor]):
    """Values copied by a worker thread; `result` waits for the copy (a
    `WAIT` scope)."""

    def __init__(self, copy: Future) -> None:
        self._copy = copy

    def result(self) -> list[tf.Tensor]:
        with TensorflowProfileBackend.scope(Scope(Component.WAIT)):
            return self._copy.result()


def _copy(values: list[tf.Tensor], device: Device | str, scopes: tuple[Scope, ...] = ()) -> list[tf.Tensor]:
    with TensorflowProfileBackend.carried(scopes), tf.device(get_tf_device(device)):
        return [tf.identity(value) for value in values]


class TensorflowTransferBackend(TransferBackend[tf.Tensor]):
    """Values are copied under the target device by a worker thread: a copy
    to a GPU returns only when the GPU has run what was queued before it
    (except int32, which TensorFlow keeps on the host), so only the worker
    waits, and the caller goes on queueing steps. The copy belongs to the
    scopes open where it started (`ProfileBackend.carried`); while a
    `MemoryRecording` splits the memory by scope, it is made at once, in
    those scopes, so that their memory is read with it."""

    _worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qewton-transfer")

    @staticmethod
    def index_dtype(n: int) -> type:
        # int32 stays on the host: copying it does not wait for the GPU
        return Int32 if n < 2**31 else Int64

    @classmethod
    def start(cls, values: list[tf.Tensor], device: Device | str) -> Transfer[tf.Tensor]:
        if MemoryRecording.running_per_scope():
            return CompletedTransfer(_copy(values, device))
        return ThreadTransfer(cls._worker.submit(_copy, values, device, TensorflowProfileBackend.open_scopes()))
