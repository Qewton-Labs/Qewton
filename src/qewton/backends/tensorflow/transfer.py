import tensorflow as tf

from qewton.backends.tensorflow.device import get_tf_device
from qewton.backends.transfer import CompletedTransfer, Transfer, TransferBackend
from qewton.config.devices import Device


class TensorflowTransferBackend(TransferBackend[tf.Tensor]):
    """Values are copied under the target device; TensorFlow runs the copy
    asynchronously on a GPU, and operations on the values wait for it."""

    @staticmethod
    def start(values: list[tf.Tensor], device: Device | str) -> Transfer[tf.Tensor]:
        with tf.device(get_tf_device(device)):
            return CompletedTransfer([tf.identity(value) for value in values])
