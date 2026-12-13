import tensorflow as tf

from qewton.backends.param import ParameterBackend
from qewton.backends.tensorflow.device import get_tf_device


class TensorflowParameterBackend(ParameterBackend[tf.Tensor]):
    """Parameters in TensorFlow are tensors, as every value: a step
    differentiates the losses as a function of them (`GradientTape.watch`),
    so there is no gradient flag."""

    @staticmethod
    def initialize(tensor: tf.Tensor) -> tf.Tensor:
        if not isinstance(tensor, tf.Tensor):
            raise TypeError(f"TensorFlow can only work with tf.Tensors, but got {type(tensor)} instead.")
        return tensor

    @staticmethod
    def to(data: tf.Tensor, device) -> tf.Tensor:
        with tf.device(get_tf_device(device)):
            return tf.identity(data)

    @staticmethod
    def requires_grad(data, requires_grad: bool) -> tf.Tensor:
        return data
