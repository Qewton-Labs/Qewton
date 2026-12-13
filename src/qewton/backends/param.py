from abc import abstractmethod
from typing import Any

from qewton.backends.base import Backend, TensorType


class ParameterBackend(Backend[TensorType], protocol=True):
    @staticmethod
    @abstractmethod
    def initialize(tensor: TensorType) -> TensorType:
        """`tensor` as a trainable parameter (e.g. with a gradient flag)."""

    @staticmethod
    @abstractmethod
    def to(data, device) -> TensorType:
        pass

    @staticmethod
    @abstractmethod
    def requires_grad(data, requires_grad: bool) -> TensorType:
        pass
