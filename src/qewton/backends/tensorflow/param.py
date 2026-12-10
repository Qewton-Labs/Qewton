import tensorflow as tf

from qewton.backends.param import ParameterBackend, initial_weights
from qewton.backends.tensorflow.device import get_tf_device
from qewton.backends.tensorflow.random import TensorflowRandomBackend
from qewton.config.devices import cpu


class TensorflowParameterBackend(ParameterBackend[tf.Tensor]):
    """Parameters in TensorFlow are tensors, as every value: a step
    differentiates the losses as a function of them (`GradientTape.watch`),
    so there is no gradient flag."""

    @staticmethod
    def initialize(shape=None, tensor=None) -> tf.Tensor:
        if tensor is not None:
            if not isinstance(tensor, tf.Tensor):
                raise TypeError(f"TensorFlow can only work with tf.Tensors, but got {type(tensor)} instead.")
            return tensor
        if shape is None:
            raise ValueError("Either 'shape' or 'tensor' must be provided to initialize.")
        shape = tuple(int(s) for s in shape)
        if len(shape) <= 1:
            with tf.device(get_tf_device(cpu)):
                return tf.zeros(shape, tf.float32)
        return initial_weights(TensorflowRandomBackend, shape)

    @staticmethod
    def to(data: tf.Tensor, device) -> tf.Tensor:
        with tf.device(get_tf_device(device)):
            return tf.identity(data)

    @staticmethod
    def requires_grad(data, requires_grad: bool) -> tf.Tensor:
        return data
