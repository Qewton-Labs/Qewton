import tensorflow as tf

from qewton.backends.tensorflow.device import get_tf_device
from qewton.backends.transfer import CompletedTransfer, Transfer, TransferBackend
from qewton.config.devices import Device
from qewton.config.dtypes import Int32, Int64


class TensorflowTransferBackend(TransferBackend[tf.Tensor]):
    """Values are copied under the target device. A copy to a GPU returns
    only when the GPU has run what was queued before it (except int32,
    which TensorFlow keeps on the host)."""

    @staticmethod
    def index_dtype(n: int) -> type:
        # int32 stays on the host: copying it does not wait for the GPU
        return Int32 if n < 2**31 else Int64

    @staticmethod
    def start(values: list[tf.Tensor], device: Device | str) -> Transfer[tf.Tensor]:
        with tf.device(get_tf_device(device)):
            return CompletedTransfer([tf.identity(value) for value in values])
