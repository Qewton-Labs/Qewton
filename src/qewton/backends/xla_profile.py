"""Attributing the kernels of programs compiled by XLA (JAX, TensorFlow)
to the scopes they came from.

XLA keeps the scopes open while a program was traced in the metadata of
its instructions (``op_name``, e.g.
``"jit(_run)/gradient/transpose(jvp(forward:fcn#3))/dot_general"``). A
kernel runs one instruction (a fusion: all instructions of its
computation); its scopes are those of the instruction.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from qewton.backends.profile import Attribution, CarriedScopes, Copy, Event, Scope, ScopeIntervals

#: An element wrapped by a transformation, e.g. ``"transpose(jvp(forward))"``.
_WRAPPED = re.compile(r"^([A-Za-z_]\w*)\((.*)\)$")
#: Wrappers that mark the backward pass.
_BACKWARD = frozenset({"transpose"})


def parse_op_name(
    op_name: str, scope_of: Callable[[str], Scope | None] = Scope.parse, backward_prefix: str | None = None
) -> Attribution | None:
    """The attribution of an instruction with metadata `op_name`: the
    scopes in its path; backward where a scope is wrapped by `transpose`
    (JAX) or the path starts with `backward_prefix` (TF's
    ``"gradient_tape"``). A scope repeated right after itself counts once
    (JAX repeats the enclosing scope as ``gradient/transpose(gradient)``).
    None if the path holds no scope.

    Args:
        op_name: The path, elements separated by ``/``.
        scope_of: The scope an element names (a backend that translates
            scope texts translates them back here).
        backward_prefix: A first element marking the backward pass.
    """
    elements = op_name.split("/")
    backward = backward_prefix is not None and elements[0] == backward_prefix
    path = []
    for element in elements:
        while (match := _WRAPPED.match(element)) is not None:
            backward = backward or match.group(1) in _BACKWARD
            element = match.group(2)
        scope = scope_of(element)
        if scope is not None and (not path or path[-1] != scope):
            path.append(scope)
    return Attribution(tuple(path), backward) if path else None


@dataclass(frozen=True)
class Instruction:
    """An instruction of a compiled program.

    Args:
        name: Its name, unique in the program.
        opcode: E.g. ``"fusion"``, ``"custom-call"`` (a library call, e.g.
            cuBLAS).
        op_name: The path of the op it was made from (scopes included);
            empty if none.
        operands: The instructions whose results it reads.
        calls: The computations it calls (a fusion its fused computation).
    """

    name: str
    opcode: str
    op_name: str = ""
    operands: tuple[str, ...] = ()
    calls: tuple[str, ...] = ()


@dataclass
class XlaProgram:
    """The instructions of a compiled program, per computation in order;
    of each the op names it was made from (of one calling computations,
    e.g. a fusion: also those of the instructions it calls)."""

    computations: dict[str, list[Instruction]] = field(default_factory=dict)
    op_names: dict[str, set[str]] = field(default_factory=dict)
    instructions: dict[str, Instruction] = field(default_factory=dict)
    computation_of: dict[str, str] = field(default_factory=dict)

    @classmethod
    def of(cls, computations: dict[str, list[Instruction]]) -> XlaProgram:
        """The program of its computations."""
        program = cls(computations)
        for key, instructions in computations.items():
            for instruction in instructions:
                program.instructions[instruction.name] = instruction
                program.computation_of[instruction.name] = key
                program.op_names[instruction.name] = {instruction.op_name} if instruction.op_name else set()
        for instructions in computations.values():
            for instruction in instructions:
                for called in instruction.calls:
                    program.op_names[instruction.name] |= program._ops_of(called)
        return program

    def _ops_of(self, computation: str) -> set[str]:
        """The op names of the instructions of `computation`."""
        found: set[str] = set()
        for instruction in self.computations.get(computation, []):
            found |= self.op_names[instruction.name]
        return found

    @classmethod
    def from_text(cls, text: str) -> XlaProgram:
        """The program of an HLO module's text (as ``compiled.as_text()``)."""
        computations: dict[str, list[Instruction]] = {}
        current = None
        for line in text.splitlines():
            header = re.match(r"^(?:ENTRY )?%?([\w.\-]+) .*\{$", line)
            if header and "(" in line and " = " not in line:
                current = header.group(1)
                computations[current] = []
                continue
            parsed = re.match(r"^\s*(?:ROOT )?%?([\w.\-]+) = (.*)$", line)
            if current is None or parsed is None:
                continue
            call = re.search(r"(?<![\w\[])([a-z][a-z0-9\-]*)\((.*?)\)(?:, |$)", parsed.group(2))
            op = re.search(r'op_name="([^"]+)"', line)
            computations[current].append(Instruction(
                parsed.group(1),
                call.group(1) if call else "",
                op.group(1) if op else "",
                tuple(re.findall(r"%([\w.\-]+)", call.group(2))) if call else (),
                tuple(re.findall(r"(?:calls|to_apply|body|condition)=%?([\w.\-]+)", line)),
            ))
        return cls.of(computations)

    def instruction_of(self, kernel: str, instruction: str | None = None) -> str | None:
        """The instruction a kernel ran: the instruction it is named after
        (``fusion_3`` runs ``fusion.3``), else `instruction` where the
        profiler names one that is not a call of a whole computation (an
        XLA command buffer); None if neither is known."""
        for name in (kernel, re.sub(r"_(\d+)$", r".\1", kernel)):
            if name in self.instructions:
                return name
        known = self.instructions.get(instruction)
        if known is not None and known.opcode != "call":
            return instruction
        return None

    def library_call_between(self, ran: set[str], runs_later: set[str]) -> str | None:
        """The library call (``custom-call``, e.g. cuBLAS) a kernel ran,
        given the instructions whose kernels ran before it (`ran`) and
        after it (`runs_later`), all of one computation: the one call none
        of whose producers runs later and none of whose users ran before
        (a call may run several kernels, a graph runs its kernels in an
        order of its own); None unless exactly one call is possible."""
        computations = {self.computation_of[name] for name in ran | runs_later if name in self.computation_of}
        if len(computations) != 1:
            return None
        (computation,) = computations
        users = self._users(computation)
        found = [
            instruction.name
            for instruction in self.computations[computation]
            if instruction.opcode == "custom-call"
            and not (self._reaches(instruction.name, self._operands, computation) & runs_later)
            and not (self._reaches(instruction.name, users, computation) & ran)
        ]
        return found[0] if len(found) == 1 else None

    def _operands(self, name: str) -> tuple[str, ...]:
        return self.instructions[name].operands

    def _users(self, computation: str):
        users: dict[str, list[str]] = {}
        for instruction in self.computations[computation]:
            for operand in instruction.operands:
                users.setdefault(operand, []).append(instruction.name)
        return lambda name: users.get(name, ())

    def _reaches(self, start: str, step: Callable[[str], Iterable[str]], computation: str) -> set[str]:
        """The instructions of `computation` reached from `start` by
        `step` (operands: its producers; users: its consumers)."""
        found: set[str] = set()
        todo = [start]
        while todo:
            for name in step(todo.pop()):
                if name not in found and self.computation_of.get(name) == computation:
                    found.add(name)
                    todo.append(name)
        return found

    def attributions(
        self, instruction: str, scope_of: Callable[[str], Scope | None] = Scope.parse,
        backward_prefix: str | None = None,
    ) -> tuple[Attribution, ...]:
        """The distinct attributions of `instruction`'s ops."""
        found = {parse_op_name(name, scope_of, backward_prefix) for name in self.op_names.get(instruction, ())}
        found.discard(None)
        return tuple(sorted(found, key=lambda a: ([s.text for s in a.path], a.backward)))


@dataclass(frozen=True)
class Span:
    """An interval a profiler recorded, in seconds since the trace started.

    Args:
        lane: The host thread or device stream it ran on.
        name: Its name (a scope's text, a launch, a kernel).
        start: Its start.
        end: Its end.
        stats: What the profiler noted about it (``correlation_id``,
            ``hlo_module``, ``hlo_op``).
    """

    lane: Any
    name: str
    start: float
    end: float
    stats: dict[str, Any] = field(default_factory=dict)


def events_of(
    host: list[Span],
    device: list[Span],
    programs: dict[str, XlaProgram],
    scope_of: Callable[[str], Scope | None] = Scope.parse,
    backward_prefix: str | None = None,
) -> list[Event]:
    """The scopes on the host and the kernels on the device as events.

    A kernel is attributed to the scopes open on the host thread that
    launched it (the host span with its ``correlation_id``; if it has none,
    see `ScopeIntervals.elsewhere`) and, in a known
    program (``hlo_module``), within them to the scopes of its instruction
    (``hlo_op``, else its name).

    Args:
        host: The host spans.
        device: The device spans (kernels, copies).
        programs: The compiled programs, by module name.
        scope_of, backward_prefix: As for :func:`parse_op_name`.
    """
    scopes, events = _host_scopes(sorted(host, key=lambda s: (s.start, -s.end)), scope_of)
    launches = {span.stats["correlation_id"]: span for span in host if "correlation_id" in span.stats}
    instructions = _instructions(sorted(device, key=lambda s: s.start), programs)
    for kernel in device:
        launch = launches.get(kernel.stats.get("correlation_id"))
        outer = () if launch is None else (scopes.at(launch.lane, launch.start)
                                           or scopes.elsewhere(launch.lane, launch.start))
        program, instruction = instructions.get(id(kernel), (None, None))
        inner = () if instruction is None else program.attributions(instruction, scope_of, backward_prefix)
        attributions = tuple(a.within(outer) for a in inner) or ((Attribution(outer),) if outer else ())
        events.append(Event(str(kernel.lane), True, kernel.name, kernel.start, kernel.end, attributions,
                            copy=Copy.of_kernel(kernel.name)))
    return events


def _instructions(kernels: list[Span], programs: dict[str, XlaProgram]) -> dict[int, tuple[XlaProgram, str]]:
    """The program and instruction of each kernel (by id) that has one: by
    its name or its noted instruction, else, for a kernel of a library
    call (cuBLAS) among known kernels of one launch, that call
    (`XlaProgram.library_call_between`)."""
    found: dict[int, tuple[XlaProgram, str]] = {}
    by_launch: dict[Any, list[Span]] = {}
    for kernel in kernels:
        program = programs.get(str(kernel.stats.get("hlo_module", "")))
        if program is None:
            continue
        by_launch.setdefault((kernel.stats.get("hlo_module"), kernel.stats.get("correlation_id")), []).append(kernel)
        instruction = program.instruction_of(kernel.name, kernel.stats.get("hlo_op"))
        if instruction is not None:
            found[id(kernel)] = (program, instruction)
    for (module, _), launched in by_launch.items():
        program = programs[str(module)]
        named = [found[id(k)][1] if id(k) in found else None for k in launched]
        for index, kernel in enumerate(launched):
            if named[index] is None:
                ran = {name for name in named[:index] if name is not None}
                runs_later = {name for name in named[index + 1:] if name is not None}
                call = program.library_call_between(ran, runs_later)
                if call is not None:
                    found[id(kernel)] = (program, call)
    return found


def _host_scopes(host: Iterable[Span], scope_of) -> tuple[ScopeIntervals, list[Event]]:
    """The scopes among the host spans (sorted by start): as intervals per
    thread and as events, each with its path."""
    host = list(host)
    intervals, events = ScopeIntervals(), []
    intervals.name_threads((span.lane, span.name) for span in host)
    for span in host:
        carried = CarriedScopes.parse(span.name)
        if carried is not None:
            events.append(intervals.carry(span.lane, span.start, span.end, carried))
            continue
        scope = scope_of(span.name)
        if scope is not None:
            events.append(intervals.event(span.lane, span.start, span.end, scope))
    return intervals, events
