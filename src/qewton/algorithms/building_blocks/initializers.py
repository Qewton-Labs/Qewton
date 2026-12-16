"""How a parameter gets its initial values: an `Initializer` draws them with
the backend's random generator, which a `ParameterNode` keys by its path in
the graph (see `ParameterNode`), so the values are the same however the
model is built and, in portable mode, in every backend."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from qewton.config.saving.saving import Serializable


@dataclass
class Fans(Serializable):
    """The axes of a parameter's shape that count its inputs and its
    outputs; the other axes form the receptive field (e.g. a convolution's
    kernel), which multiplies both.

    Args:
        inputs: The axis of the inputs, e.g. 1 for a kernel of shape
            ``(out, in, *kernel)``, 0 for a matrix of shape ``(in, out)``.
        outputs: The axis of the outputs.
    """

    inputs: int = 1
    outputs: int = 0

    def of(self, shape: tuple[int, ...]) -> tuple[int, int]:
        """The fan-in and fan-out of `shape`; both 1 below two axes."""
        if len(shape) < 2:
            return 1, 1
        receptive = math.prod(s for axis, s in enumerate(shape) if axis not in (self.inputs, self.outputs))
        return shape[self.inputs] * receptive, shape[self.outputs] * receptive


class Initializer(Serializable, ABC):
    """A rule for the initial values of a parameter."""

    @abstractmethod
    def values(self, backend: Any, shape: tuple[int, ...], dtype: type, fans: Fans) -> Any:
        """The initial values of `shape` and `dtype` on the CPU, drawn with
        `backend.random` (keyed by the caller)."""


@dataclass
class Constant(Initializer):
    """Every value `value`."""

    value: float

    def values(self, backend, shape, dtype, fans):
        return backend.math.full(shape, self.value, dtype)


@dataclass
class Zeros(Constant):
    """Every value 0, e.g. a bias."""

    value: float = 0.0


@dataclass
class Ones(Constant):
    """Every value 1, e.g. the scale of a normalization."""

    value: float = 1.0


@dataclass
class Normal(Initializer):
    """Normally distributed values."""

    std: float = 1.0
    mean: float = 0.0

    def values(self, backend, shape, dtype, fans):
        return backend.random.normal(shape, self.mean, self.std, dtype)


@dataclass
class Uniform(Initializer):
    """Uniformly distributed values in [low, high)."""

    low: float = 0.0
    high: float = 1.0

    def values(self, backend, shape, dtype, fans):
        return backend.random.uniform(shape, self.low, self.high, dtype)


@dataclass
class XavierNormal(Initializer):
    """Glorot/Xavier: normal with std ``gain * sqrt(2 / (fan_in +
    fan_out))``; keeps the variance through layers with a symmetric
    activation (gain 1 for none or a sigmoid, 5/3 for tanh)."""

    gain: float = 1.0

    def values(self, backend, shape, dtype, fans):
        fan_in, fan_out = fans.of(shape)
        return backend.random.normal(shape, 0.0, self.gain * math.sqrt(2.0 / (fan_in + fan_out)), dtype)


@dataclass
class XavierUniform(Initializer):
    """Glorot/Xavier: uniform in ``±gain * sqrt(6 / (fan_in + fan_out))``."""

    gain: float = 1.0

    def values(self, backend, shape, dtype, fans):
        fan_in, fan_out = fans.of(shape)
        bound = self.gain * math.sqrt(6.0 / (fan_in + fan_out))
        return backend.random.uniform(shape, -bound, bound, dtype)


@dataclass
class HeNormal(Initializer):
    """He/Kaiming: normal with std ``gain / sqrt(fan_in)``; keeps the
    variance through ReLU layers (gain sqrt(2))."""

    gain: float = math.sqrt(2.0)

    def values(self, backend, shape, dtype, fans):
        fan_in, _ = fans.of(shape)
        return backend.random.normal(shape, 0.0, self.gain / math.sqrt(fan_in), dtype)


@dataclass
class HeUniform(Initializer):
    """He/Kaiming: uniform in ``±gain * sqrt(3 / fan_in)``."""

    gain: float = math.sqrt(2.0)

    def values(self, backend, shape, dtype, fans):
        fan_in, _ = fans.of(shape)
        bound = self.gain * math.sqrt(3.0 / fan_in)
        return backend.random.uniform(shape, -bound, bound, dtype)


@dataclass
class LeCunNormal(Initializer):
    """LeCun: normal with std ``1 / sqrt(fan_in)``, e.g. for SELU."""

    def values(self, backend, shape, dtype, fans):
        fan_in, _ = fans.of(shape)
        return backend.random.normal(shape, 0.0, 1.0 / math.sqrt(fan_in), dtype)


def weight_init_before(activation: type | None) -> Initializer:
    """The initializer of the weights of a layer followed by `activation`
    (a node class): the one the activation declares as `weight_init`
    (e.g. He for ReLU, Xavier with gain 5/3 for tanh); Xavier normal with
    gain 1 for none or one that declares none."""
    return getattr(activation, "weight_init", XavierNormal())
