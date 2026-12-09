import contextlib
from pathlib import Path

import numpy as np
import tensorflow as tf

from qewton.backends.base import DeepLearningBackend, _checked_outputs
from qewton.backends.precision import Float32Precision
from qewton.backends.selection import register_backend
from qewton.backends.tensorflow.device import get_tf_device, qewton_device
from qewton.backends.tensorflow.dtypes import DTYPES
from qewton.backends.tensorflow.grad import TensorflowGradBackend
from qewton.backends.tensorflow.linalg import TensorflowLinAlgBackend
from qewton.backends.tensorflow.math import TensorflowMathBackend
from qewton.backends.tensorflow.nn import TensorflowNNBackend
from qewton.backends.tensorflow.optim import TensorflowOptimBackend
from qewton.backends.tensorflow.param import TensorflowParameterBackend
from qewton.backends.tensorflow.random import TensorflowRandomBackend
from qewton.backends.tensorflow.transfer import TensorflowTransferBackend
from qewton.backends.tensorflow.profile import TensorflowProfileBackend
from qewton.config.devices import Device, cpu
from qewton.config.dtypes import Float32


class TensorflowBackend(DeepLearningBackend[tf.Tensor]):
    """The backend computing with TensorFlow.

    Values are `tf.Tensor`s, parameters too (no `tf.Variable`s). Tensors are
    placed explicitly on their device, and a node computes on the device of
    its inputs (`placed`); TensorFlow would otherwise run every operation on
    its first GPU. GPU memory grows as needed, unless the user configured
    it. Compiled regions run through `tf.function`.
    """

    math = TensorflowMathBackend
    nn = TensorflowNNBackend
    grad = TensorflowGradBackend
    optim = TensorflowOptimBackend
    linalg = TensorflowLinAlgBackend
    param = TensorflowParameterBackend
    random = TensorflowRandomBackend
    transfer = TensorflowTransferBackend
    profile = TensorflowProfileBackend

    default_dtype = tf.Tensor

    dtypes = DTYPES

    @classmethod
    def get_device(cls, device: Device | str) -> str:
        return get_tf_device(device)

    @classmethod
    def available_devices(cls) -> list[Device]:
        gpus = tf.config.list_logical_devices("GPU")
        return [cpu, *(qewton_device(gpu.name) for gpu in gpus)]

    @classmethod
    def device_of(cls, data: tf.Tensor) -> Device:
        """The device of `data`; inside `tf.function` a value has no device
        yet: the device TensorFlow places computations on by default."""
        return qewton_device(data.device)

    @classmethod
    def placed(cls, values: tuple | list) -> contextlib.AbstractContextManager:
        """`tf.device` of the first tensor among `values` that has a device."""
        for value in values:
            if isinstance(value, tf.Tensor) and value.device:
                return tf.device(value.device)
        return contextlib.nullcontext()

    @classmethod
    def on(cls, device: Device | str) -> contextlib.AbstractContextManager:
        return tf.device(get_tf_device(device))

    @classmethod
    def to(cls, data: tf.Tensor, device) -> tf.Tensor:
        with tf.device(get_tf_device(device)):
            return tf.identity(data)

    @classmethod
    def move_to_same_device(cls, data, reference) -> tf.Tensor:
        if isinstance(reference, tf.Tensor) and reference.device:
            with tf.device(reference.device):
                return tf.identity(data)
        return data

    @classmethod
    def from_numpy(cls, data, dtype=Float32) -> tf.Tensor:
        return cls.build_tensor(data, dtype)

    @classmethod
    def build_tensor(cls, data, dtype=Float32, device: Device | str = cpu) -> tf.Tensor:
        native = DTYPES.native(dtype)
        with tf.device(get_tf_device(device)):
            if isinstance(data, tf.Tensor):
                return tf.identity(data if native is None else tf.cast(data, native))
            array = np.asarray(data) if native is None else np.asarray(data, tf.as_dtype(native).as_numpy_dtype)
            return tf.constant(array)

    @classmethod
    def cast_dtype(cls, data: tf.Tensor, dtype) -> tf.Tensor:
        return tf.cast(data, DTYPES.native(dtype))

    @classmethod
    def to_numpy(cls, data: tf.Tensor) -> np.ndarray:
        return data.numpy()

    @classmethod
    def save_data(cls, data, path: str | Path):
        """Saves `data` as `.npz` with its dtype; dtypes NumPy does not know
        (bfloat16) are stored as their bits."""
        path = Path(path).with_suffix(".npz")
        array = data.numpy()
        bits = array if array.dtype.isbuiltin else array.view(f"u{array.dtype.itemsize}")
        np.savez(path, data=bits, dtype=data.dtype.name)

    @classmethod
    def load_data(cls, path: str | Path) -> tf.Tensor:
        with np.load(Path(path).with_suffix(".npz")) as stored:
            dtype = tf.as_dtype(str(stored["dtype"]))
            array = stored["data"]
        if array.dtype != dtype.as_numpy_dtype:
            array = array.view(dtype.as_numpy_dtype)
        with tf.device(get_tf_device(cpu)):
            return tf.constant(array)

    @classmethod
    def memory_consumption(cls, data) -> int:
        return data.shape.num_elements() * data.dtype.size

    @classmethod
    def compile(cls, function, differentiated):
        """`tf.function` of `function`, run on the device of its inputs;
        TensorFlow differentiates it to any order. Inputs that are no
        tensors (e.g. strings, numbers of Python) are traced as constants:
        the function is traced again for other values."""
        return _Compiled(function)

    @classmethod
    def _numpy_call(cls, f, args, results) -> tuple:
        """`tf.numpy_function`: runs in `tf.function` too; outputs on the
        device of the first argument."""
        dtypes = [DTYPES.native(dtype) for _, dtype in results]

        def on_host(*arrays):
            outputs = _checked_outputs(f(*arrays), results)
            return [output.astype(dtype.as_numpy_dtype) for output, dtype in zip(outputs, dtypes)]

        outputs = tf.numpy_function(on_host, list(args), dtypes, stateful=False)
        outputs = outputs if isinstance(outputs, (list, tuple)) else [outputs]  # one output: a tensor
        for output, (shape, _) in zip(outputs, results):
            output.set_shape(shape)
        return tuple(cls.move_to_same_device(output, args[0]) if args else output for output in outputs)

    @classmethod
    def apply_float32_precision(cls, precision: Float32Precision) -> None:
        tf.config.experimental.enable_tensor_float_32_execution(precision is not Float32Precision.FULL)

    @classmethod
    def apply_determinism(cls, deterministic: bool) -> None:
        """TensorFlow's op determinism (all draws of Qewton are seeded, as
        it requires)."""
        from tensorflow.python.framework import config

        if deterministic != config.is_op_determinism_enabled():
            if deterministic:
                tf.config.experimental.enable_op_determinism()
            else:
                config.disable_op_determinism()  # public API can only enable it


class _Compiled:
    """A function of a list of inputs, run through `tf.function` on the
    device of the inputs."""

    def __init__(self, function):
        self._function = tf.function(function)

    def __call__(self, inputs: list) -> list:
        with TensorflowBackend.placed(inputs):
            return self._function(inputs)


register_backend(TensorflowBackend)
