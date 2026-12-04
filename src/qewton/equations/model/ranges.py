"""Range: where the values of a varying function lie, when they are not listed.

A varying function takes one value per instance. An array lists those values and so
fixes the instances; a Range only says where they lie, so instances can be drawn
later, as many as needed, e.g. for a network that learns u for every nu:

    problem.task(unknown=[u], varying={nu: Range(0.01, 0.1, scale=Scale.LOG)})
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from qewton.equations.numbers import is_real


class Scale(str, Enum):
    """How the instances of a `Range` spread over it: evenly (LINEAR), or evenly in
    the exponent (LOG). A string enum, so "linear" and "log" are accepted too."""

    LINEAR = "linear"
    LOG = "log"


@dataclass(frozen=True)
class Range:
    """The interval [low, high] each instance's value is taken from.

    `scale` (a `Scale`) says how instances spread over it: LINEAR evenly, LOG evenly
    in the exponent, for values over orders of magnitude (then `low` must be
    positive).
    """

    low: float
    high: float
    scale: Scale = Scale.LINEAR

    def __post_init__(self):
        for bound in (self.low, self.high):
            if not is_real(bound):
                raise TypeError(f"A range needs numbers as bounds, got {bound!r}.")
            if not math.isfinite(bound):
                raise ValueError(f"A range needs finite bounds, got {bound!r}.")
        if self.low >= self.high:
            raise ValueError(f"A range needs low < high, got [{self.low}, {self.high}].")
        try:
            object.__setattr__(self, "scale", Scale(self.scale))
        except ValueError:
            names = ", ".join(repr(s.value) for s in Scale)
            raise ValueError(
                f"`scale` must be one of {names}, got {self.scale!r}."
            ) from None
        if self.scale is Scale.LOG and self.low <= 0:
            raise ValueError(f"A log range needs low > 0, got {self.low}.")

    def sample(self, count: int, seed: int | None = None) -> np.ndarray:
        """`count` values drawn at random, uniformly on the range's scale."""
        rng = np.random.default_rng(seed)
        if self.scale is Scale.LOG:
            return np.exp(rng.uniform(math.log(self.low), math.log(self.high), count))
        return rng.uniform(self.low, self.high, count)

    def __str__(self) -> str:
        text = f"[{self.low:g}, {self.high:g}]"
        return f"{text} (log)" if self.scale is Scale.LOG else text
