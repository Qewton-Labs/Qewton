import math
from abc import abstractmethod
from typing import Any

from qewton.backends.base import Backend, TensorType
from qewton.config import dtypes as qd


def initial_weights(random: Any, shape: tuple[int, ...]) -> Any:
    """Initial weights of `shape` (at least two axes) on the CPU: Xavier
    normal with gain 5/3, the fans counted as torch counts them, drawn by
    the backend's `random` (so seeds, keyed and portable draws apply)."""
    receptive = math.prod(shape[2:])
    fan_in, fan_out = shape[1] * receptive, shape[0] * receptive
    std = 5.0 / 3.0 * math.sqrt(2.0 / (fan_in + fan_out))
    return random.normal(tuple(shape), 0.0, std, qd.Float32)


class ParameterBackend(Backend[TensorType], protocol=True):
    @staticmethod
    @abstractmethod
    def initialize(shape=None, tensor=None) -> TensorType:
        pass

    @staticmethod
    @abstractmethod
    def to(data, device) -> TensorType:
        pass

    @staticmethod
    @abstractmethod
    def requires_grad(data, requires_grad: bool) -> TensorType:
        pass
