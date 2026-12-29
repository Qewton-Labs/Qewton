"""Functions on NumPy arrays run as one function of a deep learning backend,
differentiated by the rules of its parts (:class:`HostProgram`)."""

from __future__ import annotations

import itertools
import threading
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from qewton.backends.base import DeepLearningBackend
from qewton.config import dtypes as qd
from qewton.config.devices import Device, cpu

#: A value of a program: an input or an output of one of its calls.
Slot = int

#: The shape (None, or a size None, where not known) and the Qewton dtype of a value.
ArraySpec = tuple[tuple | None, Any]


@dataclass(frozen=True, eq=False)
class HostCall:
    """One call of a function on arrays.

    Attributes:
        name: The node it computes, for errors.
        function: Takes the arrays of `reads`, returns those of `writes` (one
            array, or a tuple). If it has an attribute `vjp`, that is its
            derivative rule (see
            :class:`~qewton.algorithms.building_blocks.custom_derivative.CustomDerivative`),
            which may have one itself.
        reads: The values it reads.
        writes: The values it makes.
        is_rule: Whether it is a rule, which may give None for zeros.
    """

    name: str
    function: Callable[..., Any]
    reads: tuple[Slot, ...]
    writes: tuple[Slot, ...]
    is_rule: bool = False

    @property
    def rule(self) -> Callable[..., Any] | None:
        """The derivative rule of the function; None if it has none."""
        return getattr(self.function, "vjp", None)

    def run(self, values: dict[Slot, Any]) -> None:
        """Compute the values of `writes` from those of `reads`."""
        read = [values[slot] for slot in self.reads]
        made = self.function(*read)
        made = tuple(made) if isinstance(made, (tuple, list)) else (made,)
        if len(made) != len(self.writes):
            kind = "vjp" if self.is_rule else "forward"
            raise ValueError(f"`{kind}` of {self.name} returned {len(made)} values instead of {len(self.writes)}.")
        for slot, value, like in zip(self.writes, made, read if self.is_rule else made):
            if value is None and isinstance(like, np.ndarray):
                value = np.zeros_like(like)
            values[slot] = value if value is None else np.asarray(value)


class HostProgram:
    """Calls of functions on NumPy arrays, run as one function of a deep
    learning backend, also inside code it compiles or differentiates.

    Values between the calls stay arrays; only the inputs and the outputs
    asked for are passed between the backend and the host. Its derivative is a
    program again: the calls themselves and the rules of those the outputs
    depend on, in reverse order. It is differentiated likewise, as often as
    the rules have rules.

    The functions give the same outputs for the same inputs: a backend may
    repeat a call or leave it out. The values of the last runs are kept, so a
    derivative does not compute again what the run before it did (e.g. a
    solve), and is right also where the run is not at hand.

    Args:
        inputs: The input values.
        calls: The calls in order.
        specs: Gives, for the input values, the :data:`ArraySpec` of each of
            the given outputs.
        base: A program whose calls these start with; it computes them.
    """

    #: The runs whose values are kept.
    KEPT_RUNS = 4

    def __init__(
        self,
        inputs: Sequence[Slot],
        calls: Sequence[HostCall],
        specs: Callable[[Sequence[Any], Sequence[Slot]], Sequence[ArraySpec]],
        base: HostProgram | None = None,
    ) -> None:
        self.inputs, self.calls, self.specs, self.base = tuple(inputs), tuple(calls), specs, base
        self._runs: deque[tuple[list, dict[Slot, Any]]] = deque(maxlen=self.KEPT_RUNS)
        self._derivatives: dict[tuple, tuple[HostProgram, tuple[Slot, ...]]] = {}
        self._lock = threading.Lock()  # backends call the host from threads of their own

    def values(self, inputs: Sequence[Any]) -> dict[Slot, Any]:
        """Every value of the program for `inputs` (arrays, or other objects
        passed on as they are)."""
        with self._lock:
            for given, values in self._runs:
                if all(map(_same, given, inputs)):
                    return values
        # copies: the memory of the inputs may be written later (parameters updated in place)
        inputs = [np.array(x) if isinstance(x, np.ndarray) else x for x in inputs]
        if self.base is None:
            values, calls = dict(zip(self.inputs, inputs)), self.calls
        else:
            n = len(self.base.inputs)
            values = {**self.base.values(inputs[:n]), **dict(zip(self.inputs[n:], inputs[n:]))}
            calls = self.calls[len(self.base.calls):]
        for call in calls:
            call.run(values)
        with self._lock:
            self._runs.append((inputs, values))
        return values

    def call(
        self, backend: type[DeepLearningBackend], inputs: Sequence[Any], outputs: Sequence[Slot],
        device: Device | None = None, record: dict[Slot, Any] | None = None,
    ) -> tuple:
        """`outputs` as values of `backend` for `inputs`, differentiable.

        Args:
            backend: The backend the function belongs to.
            inputs: The input values: tensors of `backend`, on whose device the
                outputs are, or arrays and other objects, which are constants.
            outputs: The values asked for.
            device: The device of the outputs if no input is a tensor (the
                CPU by default).
            record: Filled with every value of the program as an array if the
                host runs it now, not later in a compiled function.
        """
        outputs = tuple(outputs)
        traced = [i for i, x in enumerate(inputs) if isinstance(x, backend.default_dtype)]
        fixed = [None if i in traced else x for i, x in enumerate(inputs)]
        specs = self.specs(inputs, outputs)

        def on_host(*arrays):
            given = list(fixed)
            for i, array in zip(traced, arrays):
                given[i] = np.asarray(array)
            values = self.values(given)
            if record is not None:
                record.update(values)
            return tuple(values[slot] for slot in outputs)

        if not traced or not outputs:  # nothing to differentiate
            tensors = [inputs[i] for i in traced]
            if any(map(backend.is_traced, tensors)):
                return ()
            made = on_host(*map(backend.to_numpy, tensors))
            return tuple(backend.build_tensor(x, dtype, device or cpu) for x, (_, dtype) in zip(made, specs))

        def compute(*tensors):
            return backend.numpy_call(on_host, tensors, specs)

        def rule(tensors, made, cotangents):
            given = list(fixed)
            for i, x in zip(traced, tensors):
                given[i] = x
            towards = tuple(self.inputs[i] for i, x in zip(traced, tensors) if _is_floating(backend, x))
            derivative, gradients = self.derivative(outputs, towards)
            cotangents = [
                c if c is not None and _is_floating(backend, y) else backend.math.zeros_like(y)
                for y, c in zip(made, cotangents)
            ]
            asked = tuple(slot for slot in gradients if slot is not None)
            found = dict(zip(asked, derivative.call(backend, (*given, *cotangents), asked))) if asked else {}
            of_input = dict(zip(towards, gradients))
            return tuple(found.get(of_input.get(self.inputs[i])) for i in traced)

        return backend.grad.custom_vjp(compute, rule)(*(inputs[i] for i in traced))

    def derivative(self, outputs: tuple[Slot, ...], towards: tuple[Slot, ...]) -> tuple[HostProgram, tuple]:
        """The vector-Jacobian product of `outputs` with respect to the inputs
        `towards`: a program of the inputs and a cotangent per output, and its
        value for each of `towards` (None where no output depends on it).

        Raises:
            ValueError: If a call the outputs depend on has no rule.
        """
        if (outputs, towards) not in self._derivatives:
            self._derivatives[outputs, towards] = self._differentiated(outputs, towards)
        return self._derivatives[outputs, towards]

    def _differentiated(self, outputs, towards) -> tuple[HostProgram, tuple]:
        new = itertools.count(1 + max([*self.inputs, *(s for call in self.calls for s in call.writes)], default=0))
        # what `towards` reaches: rules of other calls are not needed
        reached = set(towards)
        for call in self.calls:
            if not reached.isdisjoint(call.reads):
                reached.update(call.writes)
        cotangents = [next(new) for _ in outputs]
        parts: dict[Slot, list[Slot]] = {slot: [c] for slot, c in zip(outputs, cotangents)}
        calls: list[HostCall] = []

        def total(slot: Slot) -> Slot:
            """The cotangent of `slot`: the sum over what reads it."""
            found = parts.get(slot, [])
            if len(found) == 1:
                return found[0]
            made = next(new)
            calls.append(HostCall("a sum", _Sum(), tuple(found), (made,)) if found
                         else HostCall("zeros", _ZerosLike(), (slot,), (made,)))
            parts[slot] = [made]
            return made

        for call in reversed(self.calls):
            if reached.isdisjoint(call.reads) or not any(slot in parts for slot in call.writes):
                continue
            if call.rule is None:
                raise ValueError(_missing_rule(call))
            given = tuple(total(slot) for slot in call.writes)
            made = tuple(next(new) for _ in call.reads)
            calls.append(HostCall(call.name, call.rule, (*call.reads, *call.writes, *given), made, is_rule=True))
            for slot, part in zip(call.reads, made):
                if slot in reached:
                    parts.setdefault(slot, []).append(part)
        gradients = tuple(total(slot) if slot in parts else None for slot in towards)
        place = {slot: i for i, slot in enumerate(self.inputs)}
        like = {gradient: place[slot] for slot, gradient in zip(towards, gradients) if gradient is not None}

        def specs(inputs, asked):
            return tuple(_spec_of(inputs[like[slot]]) for slot in asked)

        program = HostProgram((*self.inputs, *cotangents), (*self.calls, *calls), specs, base=self)
        return program, gradients


def _same(first: Any, second: Any) -> bool:
    if isinstance(first, np.ndarray) and isinstance(second, np.ndarray):
        return first.dtype == second.dtype and np.array_equal(first, second)
    return first is second


def _is_floating(backend: type[DeepLearningBackend], x: Any) -> bool:
    return not qd.is_not_floating(backend.dtype_of(x))


def _spec_of(x: Any) -> ArraySpec:
    """The spec of a value like `x`, a tensor of an imported backend."""
    from qewton.backends.selection import resolve_backend

    return tuple(None if n is None else int(n) for n in x.shape), resolve_backend(x).dtype_of(x)


def _missing_rule(call: HostCall) -> str:
    if call.is_rule:
        return (
            f"A derivative of the derivative of {call.name} is needed, but its rule `vjp` computes in NumPy and is "
            "not differentiated again. Give a node as `vjp` that has a `vjp` of its own (see CustomDerivative)."
        )
    return f"{call.name} computes in NumPy and has no derivative; give it a rule, `vjp` (see CustomDerivative)."


class _Sum:
    """The sum of arrays; `vjp` gives each the cotangent."""

    def __call__(self, *parts):
        return sum(parts[1:], parts[0])

    @property
    def vjp(self):
        return _Repeat()


class _Repeat:
    """The rule of a sum of n arrays, of (parts, sum, cotangent)."""

    def __call__(self, *given):
        return (given[-1],) * (len(given) - 2)

    @property
    def vjp(self):
        return _Collect()


class _Collect:
    """The rule of `_Repeat`, of (parts, sum, cotangent, its n outputs, their
    cotangents)."""

    def __call__(self, *given):
        n = (len(given) - 2) // 3
        return (*(None,) * (n + 1), sum(given[-n + 1:], given[-n]) if n > 1 else given[-1])


class _ZerosLike:
    """Zeros like an array; nothing depends on it."""

    def __call__(self, like):
        return np.zeros_like(like)

    @property
    def vjp(self):
        return _Nothing(reads=1, writes=1)


class _Nothing:
    """The rule of a function that depends on none of its `reads` inputs: no
    cotangents, to any order."""

    def __init__(self, reads: int, writes: int) -> None:
        self.reads, self.writes = reads, writes

    def __call__(self, *given):
        return (None,) * self.reads

    @property
    def vjp(self):
        return _Nothing(reads=self.reads + 2 * self.writes, writes=self.reads)
