import math

import tensorflow as tf

from qewton.backends.param import ParameterBackend
from qewton.backends.tensorflow.device import get_tf_device
from qewton.backends.tensorflow.random import GENERATOR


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
            return tf.zeros(shape, tf.float32)
        # Xavier normal with gain 5/3, fans as torch counts them
        receptive = math.prod(shape[2:])
        fan_in, fan_out = shape[1] * receptive, shape[0] * receptive
        std = 5.0 / 3.0 * math.sqrt(2.0 / (fan_in + fan_out))
        return std * GENERATOR.normal(shape, dtype=tf.float32)

    @staticmethod
    def to(data: tf.Tensor, device) -> tf.Tensor:
        with tf.device(get_tf_device(device)):
            return tf.identity(data)

    @staticmethod
    def requires_grad(data, requires_grad: bool) -> tf.Tensor:
        return data
