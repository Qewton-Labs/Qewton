"""Steps computing on the host inside a plan of a deep learning backend
(:class:`HostSteps`)."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from qewton.backends.base import DeepLearningBackend
from qewton.backends.selection import backend_of
from qewton.config import dtypes as qd
from qewton.config.devices import DataParallel, Device
from qewton.graphs.host_program import ArraySpec, HostCall, HostProgram, Slot
from qewton.graphs.node_properties import NodeProperty
from qewton.graphs.splits import flat_dims
from qewton.graphs.transfers import port_place
from qewton.optim.base import EvaluationPhase

if TYPE_CHECKING:
    from qewton.graphs.plan import Place, Step


@dataclass(frozen=True, eq=False)
class HostSteps:
    """Steps on the host that run together, as one function of the backend
    they are called from (:class:`~qewton.graphs.host_program.HostProgram`):
    values between them stay arrays, and a gradient passes through them by
    the rules of their nodes.

    A plan runs them in place of the steps and of the transfers between them
    and the backend; the function makes these copies.

    Attributes:
        steps: The steps, each with a
            :class:`~qewton.graphs.transfers.CalledFrom` of the same backend.
        transfers: The transfers of their results to the backend.
        backend: The backend they are called from.
        placement: Where its values lie.
        sources: The places they read.
        outputs: The places they fill: every result as an array, and those
            read in the backend there.
        in_backend: For each result read in the backend, its place there and
            the place of the array.
    """

    steps: tuple[Step, ...]
    transfers: tuple
    backend: type[DeepLearningBackend]
    placement: Device | DataParallel | None
    sources: tuple[Place, ...]
    in_backend: dict[Place, Place]
    outputs: tuple[Place, ...] = field(init=False)
    _programs: dict[EvaluationPhase, HostProgram] = field(init=False, default_factory=dict, repr=False)

    states = ()
    random = None
    inputs = None
    problem = None

    def __post_init__(self) -> None:
        results = (place for step in self.steps for place in step.outputs)
        object.__setattr__(self, "outputs", (*results, *self.in_backend))

    @property
    def scope(self):
        """The scope of its first step, which stands for all."""
        return self.steps[0].scope

    @property
    def properties(self) -> frozenset[NodeProperty]:
        """What all its nodes declare; it is traceable only if the backend
        compiles calls of the host."""
        common = frozenset.intersection(*(step.properties for step in self.steps))
        return common if self.backend.compiles_host_calls else common - {NodeProperty.TRACEABLE}

    def scoped(self) -> contextlib.AbstractContextManager:
        """The context they run in, as :meth:`~qewton.graphs.plan.Step.scoped`."""
        return self.backend.profile.scope(self.scope)

    def run(self, inputs: Sequence[Any], mode: EvaluationPhase, arrays_asked: Sequence[Place] = ()) -> dict[Place, Any]:
        """The values of `outputs` for the values of `sources`: arrays where
        the host runs now; inside a function being compiled only what is
        read in the backend, and the results `arrays_asked` as its values."""
        slots = self._slots
        program = self._program(mode)
        asked = tuple(dict.fromkeys(slots[array] for array in (*self.in_backend.values(), *arrays_asked)))
        record: dict[Slot, Any] = {}
        device = None if self.placement is None else self.placement.local_device
        found = dict(zip(asked, program.call(self.backend, inputs, asked, device, record)))
        values = {place: found[slots[array]] for place, array in self.in_backend.items()}
        if record:
            values.update({place: record[slots[place]] for step in self.steps for place in step.outputs})
        else:
            values.update({place: found[slots[place]] for place in arrays_asked})
        return values

    @property
    def _slots(self) -> dict[Place, Slot]:
        results = (place for step in self.steps for place in step.outputs)
        return {place: slot for slot, place in enumerate((*self.sources, *results))}

    def _program(self, mode: EvaluationPhase) -> HostProgram:
        if mode not in self._programs:
            self._programs[mode] = HostProgram(range(len(self.sources)), self._calls(mode), self._specs)
        return self._programs[mode]

    def _calls(self, mode: EvaluationPhase) -> list[HostCall]:
        slots = self._slots
        return [
            HostCall(
                step.node.name,
                _InMode(step.node, mode),
                tuple(slots[array if array in slots else place]
                      for array, place in zip(step.sources, step.called_from.sources)),
                tuple(slots[place] for place in step.outputs),
            )
            for step in self.steps
        ]

    def _specs(self, inputs: Sequence[Any], asked: Sequence[Slot]) -> tuple[ArraySpec, ...]:
        """The shapes and dtypes of results, from their matched
        configurations: sizes as in the `inputs` of this run (e.g. of its
        batch), an element dtype not declared as that of the first floating
        input. A shape that is not known is left open; in a function being
        compiled, which needs it, it is that of the first input of the node,
        and the call raises if that is wrong."""
        config_of = self.steps[0].called_from.config_of
        tensors = [(place, x) for place, x in zip(self.sources, inputs) if backend_of(x) is not None]
        dtypes = [backend_of(x).dtype_of(x) for _, x in tensors]
        floating = next((dtype for dtype in dtypes if not qd.is_not_floating(dtype)), qd.Float32)
        sizes = None
        for place, x in tensors:
            config = config_of(port_place(place))
            if config is None:
                continue
            sizes = sizes or _RunSizes(config.matching)
            sizes.take(config, x.shape)
        compiling = any(self.backend.is_traced(x) for _, x in tensors)
        slots = self._slots
        shapes = {slot: getattr(x, "shape", None) for slot, x in enumerate(inputs)}
        specs: dict[Slot, ArraySpec] = {}
        for step, call in zip(self.steps, self._calls(EvaluationPhase.PREDICT)):  # only what they read
            for place in step.outputs:
                config = config_of(place)
                shape = None if config is None else (sizes or _RunSizes(config.matching)).shape(config)
                if compiling and (shape is None or None in shape):
                    shape = shapes[call.reads[0]]
                element = None if config is None else config.element_dtype
                shapes[slots[place]] = shape
                specs[slots[place]] = shape, element if any(element is e for e in qd.ELEMENT_DTYPES) else floating
        return tuple(specs[slot] for slot in asked)


class _InMode:
    """A node called in an evaluation phase: a compiled function may call it
    after another phase was set."""

    def __init__(self, node, mode: EvaluationPhase) -> None:
        self.node, self.mode = node, mode

    def __call__(self, *arrays):
        self.node.set_mode(self.mode)
        return self.node(*arrays)

    @property
    def vjp(self):
        return getattr(self.node, "vjp", None)


class _RunSizes:
    """The sizes of dims in one run: those of its inputs, and of dims
    computed from them; else those of the matching."""

    def __init__(self, matching) -> None:
        self.matching = matching
        self._given: dict = {}

    def take(self, config, shape) -> None:
        """Take the sizes of a value of `shape` described by `config`."""
        dims = flat_dims(self.matching, config)
        if len(dims) == len(shape) and not any(d.is_ellipsis for d in dims):
            for d, n in zip(dims, shape):
                if n is not None:
                    self._given[self.representative(d)] = int(n)

    def representative(self, item):
        return self.matching.representative(item)

    def expand(self, items) -> list:
        return self.matching.expand(items)

    def size(self, item) -> int | None:
        item = self.representative(item)
        if item in self._given:
            return self._given[item]
        size = item.size_in(self)
        return self.matching.size(item) if size is None else size

    def shape(self, config) -> tuple | None:
        """The shape of a value described by `config`; None if its number of
        dims is not known."""
        dims = flat_dims(self.matching, config)
        return None if any(d.is_ellipsis for d in dims) else tuple(map(self.size, dims))
