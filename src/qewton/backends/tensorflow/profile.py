import contextlib
import re
import tempfile
from pathlib import Path

import tensorflow as tf
from tensorflow.compiler.xla.service import hlo_pb2
from tensorflow.tsl.profiler.protobuf import xplane_pb2

from qewton.backends.profile import DeviceTrace, Event, MemoryStats, NamedScope, ProfileBackend, Scope
from qewton.backends.tensorflow.parallel import TensorflowParallelBackend
from qewton.backends.xla_profile import Instruction, Span, XlaProgram, events_of
from qewton.config.devices import CUDA, Device

#: The prefix TensorFlow gives the ops of a gradient.
BACKWARD_PREFIX = "gradient_tape"


class ScopeNames:
    """The names of scopes in TensorFlow graphs: `tf.name_scope` allows only
    letters, digits and ``_.->/``, so a scope's text is translated, and
    translated back when a trace reads op names. TensorFlow appends
    ``_<n>`` to a name used again in one graph."""

    _scopes: dict[str, Scope] = {}
    _names: dict[Scope, str] = {}

    @classmethod
    def name(cls, scope: Scope) -> str:
        if scope not in cls._names:
            name = re.sub(r"[^A-Za-z0-9_.\->]", "-", scope.text.replace(":", "."))
            while name in cls._scopes:
                name += "-"
            cls._names[scope], cls._scopes[name] = name, scope
        return cls._names[scope]

    @classmethod
    def scope(cls, name: str) -> Scope | None:
        """The scope named `name` in a graph; None if it names none."""
        found = cls._scopes.get(name)
        if found is None and (base := re.sub(r"_\d+$", "", name)) != name:
            found = cls._scopes.get(base)
        return found if found is not None else Scope.parse(name)


class TensorflowTrace(DeviceTrace):
    """`tf.profiler.experimental` at its default levels (TensorFlow 2.20
    ignores `ProfilerOptions`: no Python tracing, no events per graph op),
    its XPlane read when the context closes. Kernels are attributed by the
    scopes of the host thread that launched them and, in a program
    compiled by XLA, by the scopes of their instruction (the program is in
    the trace). Without XLA, a graph's kernels and an eager backward pass
    get only the scopes around the call (`ScopeIntervals.elsewhere`)."""

    def __init__(self) -> None:
        super().__init__()
        self._directory: tempfile.TemporaryDirectory | None = None

    def _start(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        tf.profiler.experimental.start(self._directory.name)

    def _stop(self) -> None:
        tf.profiler.experimental.stop()
        try:
            (path,) = Path(self._directory.name).glob("**/*.xplane.pb")
            space = xplane_pb2.XSpace()
            space.ParseFromString(path.read_bytes())
            self.events = _events(space)
        finally:
            self._directory.cleanup()


def _events(space) -> list[Event]:
    host, device, programs = [], [], {}
    spans = []
    for plane in space.planes:
        if plane.name == "/host:metadata":
            programs.update(_programs(plane))
        elif plane.name.startswith("/host:CPU") or plane.name.startswith("/device:GPU"):
            spans.extend((plane.name.startswith("/device"), span) for span in _spans(plane))
    if not spans:
        return []
    origin = min(span.start for _, span in spans)
    for on_device, span in spans:
        shifted = Span(span.lane, span.name, span.start - origin, span.end - origin, span.stats)
        (device if on_device else host).append(shifted)
    return events_of(host, device, programs, ScopeNames.scope, BACKWARD_PREFIX)


def _spans(plane):
    """The spans of a plane, in seconds of the profiler's clock."""
    metadata, stat_names = plane.event_metadata, plane.stat_metadata
    device = plane.name.startswith("/device")
    for line in plane.lines:
        lane = f"{plane.name.removeprefix('/device:')} {line.name}" if device else line.id
        for event in line.events:
            stats = {stat_names[s.metadata_id].name: _value(s, stat_names)
                     for s in list(metadata[event.metadata_id].stats) + list(event.stats)}
            start = (line.timestamp_ns * 1000 + event.offset_ps) * 1e-12
            yield Span(lane, metadata[event.metadata_id].name, start, start + event.duration_ps * 1e-12, stats)


def _value(stat, stat_names):
    kind = stat.WhichOneof("value")
    if kind == "ref_value":
        return stat_names[stat.ref_value].name
    return getattr(stat, kind) if kind else None


def _programs(plane) -> dict[str, XlaProgram]:
    """The programs compiled by XLA in the trace, by module name."""
    programs = {}
    for metadata in plane.event_metadata.values():
        for stat in metadata.stats:
            proto = hlo_pb2.HloProto()
            proto.ParseFromString(stat.bytes_value)
            module = proto.hlo_module
            names = {c.id: c.name for c in module.computations}
            instructions = {i.id: i.name for c in module.computations for i in c.instructions}
            computations = {
                c.name: [Instruction(i.name, i.opcode, i.metadata.op_name,
                                     tuple(instructions[k] for k in i.operand_ids if k in instructions),
                                     tuple(names[k] for k in i.called_computation_ids if k in names))
                         for i in c.instructions]
                for c in module.computations
            }
            programs[module.name] = XlaProgram.of(computations)
    return programs


class TensorflowProfileBackend(ProfileBackend[tf.Tensor]):
    """Memory is that of TensorFlow's GPU allocator. A scope is a profiler
    annotation (on the host) and, while tracing, a `tf.name_scope` (names
    in graphs and compiled programs)."""

    @staticmethod
    def wait(values: list[tf.Tensor]) -> None:
        """`sync_devices`; on several ranks, where `MultiWorkerMirroredStrategy`
        does not allow it, an element of every value is read (it is there
        once the work queued before it on its device has run)."""
        if not values:
            return
        if TensorflowParallelBackend.world() == 1:
            tf.test.experimental.sync_devices()
            return
        for value in values:
            if isinstance(value, tf.Tensor) and value.shape.num_elements():
                tf.reshape(value, [-1])[:1].numpy()

    @staticmethod
    def memory(device: Device) -> MemoryStats | None:
        if not isinstance(device, CUDA):
            return None
        info = tf.config.experimental.get_memory_info(f"GPU:{device.index}")
        return MemoryStats(info["current"], info["peak"])

    @staticmethod
    def reset_peak(device: Device) -> bool:
        if not isinstance(device, CUDA):
            return False
        tf.config.experimental.reset_memory_stats(f"GPU:{device.index}")
        return True

    @staticmethod
    def _scope(scope: Scope) -> contextlib.AbstractContextManager:
        # a name scope while a `tf.function` is traced
        names = tf.name_scope(ScopeNames.name(scope)) if tf.inside_function() else None
        return NamedScope(tf.profiler.experimental.Trace(scope.text), names)

    @staticmethod
    def _annotation(text: str) -> contextlib.AbstractContextManager:
        return tf.profiler.experimental.Trace(text)

    @staticmethod
    def trace(device: Device) -> TensorflowTrace:
        return TensorflowTrace()

    @staticmethod
    def is_out_of_memory(error: BaseException) -> bool:
        return isinstance(error, tf.errors.ResourceExhaustedError)

    @staticmethod
    def environment(device: Device) -> dict[str, str]:
        found = {"tensorflow": tf.__version__}
        if isinstance(device, CUDA):
            gpu = tf.config.list_physical_devices("GPU")[device.index]
            found["cuda"] = str(tf.sysconfig.get_build_info().get("cuda_version"))
            found["device"] = tf.config.experimental.get_device_details(gpu).get("device_name", gpu.name)
        return found
