import contextlib
import difflib
import re
from dataclasses import dataclass

import torch
from torch._C._profiler import _ExperimentalConfig
from torch.profiler import ProfilerActivity, profile, record_function

from qewton.backends.profile import (
    Attribution,
    CarriedScopes,
    Component,
    Copy,
    DeviceTrace,
    Event,
    MemoryStats,
    ProfileBackend,
    Scope,
    ScopeIntervals,
)
from qewton.backends.torch.device import get_torch_device
from qewton.config.devices import CUDA, Device

#: The scope a CUDA graph step runs its eager template in, and its replays
#: in, per recording (see `TorchTrace`).
TEMPLATE, REPLAY = "template", "replay"


def template_scope(recording: int) -> Scope:
    return Scope(Component.STEP, f"{TEMPLATE} {recording}")


def replay_scope(recording: int) -> Scope:
    return Scope(Component.STEP, f"{REPLAY} {recording}")


@dataclass
class _Kernel:
    lane: str
    name: str
    start: float
    end: float
    attribution: Attribution | None
    launch: int  # correlation id of the launch

    def event(self, attributions: tuple[Attribution, ...]) -> Event:
        return Event(self.lane, True, self.name, self.start, self.end, attributions, copy=Copy.of_kernel(self.name))


class TorchTrace(DeviceTrace):
    """`torch.profiler` (CPU activities, and CUDA for a trace of a GPU).
    Where a GPU exists, the first trace takes its profiling interface
    (CUPTI) for the rest of the process: the profilers of JAX and
    TensorFlow record no kernels after it. A kernel is attributed
    to the scopes open on the host thread that launched it; a backward
    kernel, launched by autograd's thread, to the forward operation it
    differentiates (same `sequence_nr`), marked backward.

    A step replayed as a CUDA graph launches its kernels without Python:
    in a trace, it runs eagerly once per recording (its template, in
    `template_scope`), and the kernels of its replays (in `replay_scope`)
    get the attributions of the template's kernels they align with (a
    replay runs the template's kernels in their order). The template ran
    in place of a replay: its kernels are reported as those of an eager
    step."""

    def __init__(self, cuda: bool) -> None:
        super().__init__()
        self._cuda = cuda
        self._profiler: profile | None = None
        #: The recordings whose template ran in this trace.
        self.templated: set[int] = set()

    def _start(self) -> None:
        activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self._cuda else [])
        # every thread: work other threads do for a step (e.g. copying data) shows on their lanes
        self._profiler = profile(activities=activities, acc_events=True,
                                 experimental_config=_ExperimentalConfig(profile_all_threads=True))
        self._profiler.start()

    def _stop(self) -> None:
        self._profiler.stop()
        self.events = self._events(self._profiler.profiler.kineto_results.events())

    def _events(self, raw: list) -> list[Event]:
        if not raw:
            return []
        origin = min(e.start_ns() for e in raw)

        def seconds(ns: int) -> float:
            return (ns - origin) * 1e-9

        host = sorted((e for e in raw if e.device_type() == torch.autograd.DeviceType.CPU),
                      key=lambda e: (e.start_ns(), -e.duration_ns()))
        scopes, events = ScopeIntervals(), []
        scopes.name_threads((e.start_thread_id(), e.name()) for e in host)
        for e in host:
            thread, start, end = e.start_thread_id(), seconds(e.start_ns()), seconds(e.end_ns())
            if (carried := CarriedScopes.parse(e.name())) is not None:
                events.append(scopes.carry(thread, start, end, carried))
                continue
            if (scope := Scope.parse(e.name())) is None:
                continue
            path = scopes.add(thread, start, end, scope)
            if not _marks_recording(scope):  # recording marks only serve the attribution
                events.append(Event(scopes.lane(thread), False, e.name(), start, end,
                                    (Attribution(_unmarked(path)),)))
        # kernels launched through the runtime (cudaLaunchKernel) or the driver (cuLaunchKernel, e.g. cutlass)
        launches = {e.correlation_id(): e for e in host if e.activity_type() in ("cuda_runtime", "cuda_driver")}
        forward = _forward_paths(host, scopes, seconds)
        backward = _backward_functions(host, seconds)
        kernels = []
        for e in raw:
            if e.device_type() != torch.autograd.DeviceType.CUDA or e.is_user_annotation():
                continue
            launch = launches.get(e.correlation_id())
            attribution = None
            if launch is not None:
                thread, time = launch.start_thread_id(), seconds(launch.start_ns())
                path = scopes.at(thread, time)
                inside, sequence = backward.get(thread, _BackwardFunctions([])).at(time)
                if inside:
                    path = forward.get(sequence) or path or scopes.elsewhere(thread, time)
                if path:
                    attribution = Attribution(path, backward=inside)
            kernels.append(_Kernel(f"GPU:{e.device_index()} stream {e.device_resource_id()}", e.name(),
                                   seconds(e.start_ns()), seconds(e.end_ns()), attribution, e.correlation_id()))
        return events + _replays_attributed(kernels)


def _forward_paths(host: list, scopes: ScopeIntervals, seconds) -> dict[int, tuple[Scope, ...]]:
    """The scope path of each forward operation that autograd records, by
    its `sequence_nr` (of the operations sharing one, the last: the
    innermost, or one that reuses an earlier one's number)."""
    paths: dict[int, tuple[Scope, ...]] = {}
    for e in host:
        if e.sequence_nr() >= 0 and e.activity_type() == "cpu_op" and not e.name().startswith("autograd::engine"):
            path = scopes.at(e.start_thread_id(), seconds(e.start_ns()))
            if path:
                paths[e.sequence_nr()] = path
    return paths


@dataclass
class _BackwardFunctions:
    """The backward functions autograd ran on one thread: (start, end,
    sequence_nr; -1 where none, e.g. accumulating a gradient)."""

    spans: list

    def at(self, time: float) -> tuple[bool, int]:
        """Whether a backward function runs at `time`, and the
        `sequence_nr` of the innermost one."""
        found = None
        for start, end, sequence in self.spans:
            if start <= time <= end:
                found = sequence
        return found is not None, -1 if found is None else found


def _backward_functions(host: list, seconds) -> dict[int, _BackwardFunctions]:
    by_thread: dict[int, list] = {}
    for e in host:
        if e.name().startswith("autograd::engine::evaluate_function"):
            by_thread.setdefault(e.start_thread_id(), []).append(
                (seconds(e.start_ns()), seconds(e.end_ns()), e.sequence_nr()))
    return {thread: _BackwardFunctions(spans) for thread, spans in by_thread.items()}


def _replays_attributed(kernels: list[_Kernel]) -> list[Event]:
    """The kernels as events: those of replays attributed as the template
    kernels they align with (a template's own kernels ran, eagerly, in
    the step that first used the recording)."""
    templates: dict[str, list[_Kernel]] = {}
    replays: dict[tuple[str, int], list[_Kernel]] = {}
    events = []
    for kernel in kernels:
        marker = _recording_marker(kernel.attribution)
        if marker is None:
            events.append(kernel.event(() if kernel.attribution is None else (kernel.attribution,)))
        elif marker[0] == TEMPLATE:
            templates.setdefault(marker[1], []).append(kernel)
            attribution = Attribution(_unmarked(kernel.attribution.path), kernel.attribution.backward)
            events.append(kernel.event((attribution,)))
        else:
            replays.setdefault((marker[1], kernel.launch), []).append(kernel)
    for (recording, _), replayed in replays.items():
        template = templates.get(recording, [])
        matched = _aligned(template, replayed)
        for kernel in replayed:
            outer = _unmarked(kernel.attribution.path)
            inner = matched.get(id(kernel))
            attributions = (Attribution(outer),) if inner is None else (inner.within(outer),)
            events.append(kernel.event(attributions))
    return events


def _recording_marker(attribution: Attribution | None) -> tuple[str, str] | None:
    """(`TEMPLATE` or `REPLAY`, recording) if `attribution` is inside a
    template or replay scope."""
    if attribution is None:
        return None
    for scope in attribution.path:
        if _marks_recording(scope):
            kind, _, recording = scope.label.partition(" ")
            return kind, recording
    return None


def _unmarked(path: tuple[Scope, ...]) -> tuple[Scope, ...]:
    return tuple(scope for scope in path if not _marks_recording(scope))


def _marks_recording(scope: Scope) -> bool:
    return scope.component is Component.STEP and (scope.label or "").partition(" ")[0] in (TEMPLATE, REPLAY)


def _aligned(template: list[_Kernel], replayed: list[_Kernel]) -> dict[int, Attribution]:
    """The attribution, within the template step, of each replayed kernel
    matched (by name, in order) to a template kernel."""
    matcher = difflib.SequenceMatcher(
        a=[_kernel_kind(k.name) for k in template], b=[_kernel_kind(k.name) for k in replayed], autojunk=False)
    found = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            source = template[block.a + offset].attribution
            if source is not None:
                found[id(replayed[block.b + offset])] = _within_template(source)
    return found


def _within_template(attribution: Attribution) -> Attribution:
    """`attribution` without the scopes up to its template scope."""
    for index, scope in enumerate(attribution.path):
        if scope.component is Component.STEP and (scope.label or "").startswith(TEMPLATE):
            return Attribution(attribution.path[index + 1:], attribution.backward)
    return attribution


def _kernel_kind(name: str) -> str:
    """A kernel's name as recorded in and outside CUDA graphs (copies and
    sets are named apart)."""
    return _GRAPH_NAMES.get(name, re.sub(r"^(Memset|Memcpy) .*$", r"\1", name))


#: Copies and sets that a CUDA graph runs as kernels of other names.
_GRAPH_NAMES = {"memcpy32_post": "Memcpy", "memset32_post": "Memset"}


class TorchProfileBackend(ProfileBackend[torch.Tensor]):
    """Memory is that of torch's CUDA caching allocator held by tensors
    (`memory_allocated`), not the blocks it keeps for reuse. A scope is a
    `record_function` while a trace runs and nothing otherwise (it would
    cost microseconds)."""

    @staticmethod
    def wait(values: list[torch.Tensor]) -> None:
        for device in {value.device for value in values if value.device.type == "cuda"}:
            torch.cuda.synchronize(device)

    @staticmethod
    def memory(device: Device) -> MemoryStats | None:
        if not isinstance(device, CUDA):
            return None
        # torch.cuda.memory_allocated flattens all statistics into a dict
        # (~80 µs); a memory recording reads at every scope.
        if not torch.cuda.is_initialized():
            return MemoryStats(0, 0)
        index = torch.cuda._get_device_index(get_torch_device(device), optional=True)
        allocated = torch._C._cuda_memoryStats(index)["allocated_bytes"]["all"]
        return MemoryStats(allocated["current"], allocated["peak"])

    @staticmethod
    def reset_peak(device: Device) -> bool:
        if not isinstance(device, CUDA):
            return False
        torch.cuda.reset_peak_memory_stats(get_torch_device(device))
        return True

    @classmethod
    def scope(cls, scope: Scope) -> contextlib.AbstractContextManager:
        """As :meth:`ProfileBackend.scope`; inside `torch.compile` (a step
        compiled as a whole) nothing: the compiled program is measured as a
        whole, and reading the host there would make torch compile it
        again whenever a measurement starts."""
        if torch.compiler.is_compiling():
            return contextlib.nullcontext()
        return super().scope(scope)

    @staticmethod
    def _scope(scope: Scope) -> contextlib.AbstractContextManager:
        return contextlib.nullcontext() if TorchTrace.running is None else record_function(scope.text)

    @staticmethod
    def _annotation(text: str) -> contextlib.AbstractContextManager:
        return contextlib.nullcontext() if TorchTrace.running is None else record_function(text)

    @staticmethod
    def trace(device: Device) -> TorchTrace:
        return TorchTrace(isinstance(device, CUDA))

    @staticmethod
    def is_out_of_memory(error: BaseException) -> bool:
        return isinstance(error, torch.OutOfMemoryError)

    @staticmethod
    def environment(device: Device) -> dict[str, str]:
        found = {"torch": torch.__version__}
        if isinstance(device, CUDA):
            found["cuda"] = str(torch.version.cuda)
            found["device"] = torch.cuda.get_device_name(get_torch_device(device))
        return found
