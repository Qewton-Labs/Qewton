import contextlib
import functools
import gzip
import itertools
import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jaxlib
from jax._src.core import trace_state_clean  # no public API tells whether JAX traces

from qewton.backends.jax.device import get_jax_device
from qewton.backends.jax.parallel import JaxParallelBackend, OverRanks
from qewton.backends.profile import DeviceTrace, Event, MemoryStats, NamedScope, ProfileBackend, Scope
from qewton.backends.xla_profile import Span, XlaProgram, events_of
from qewton.config.devices import CUDA, Device


class JaxProgram:
    """A function compiled by `jax.jit` under a name of its own: the name of
    its compiled module (``jit_<name>_<n>``), so a trace can tell its
    kernels from those of other programs. At its first call in a running
    trace it gives the trace its compiled text, to attribute its kernels
    (compiling it once more, which that call's time includes).

    Args:
        function: The function.
        name: What it computes, e.g. ``"step"``.
        over_ranks: Whether, on several ranks, the function runs over them
            (:class:`~qewton.backends.jax.parallel.OverRanks`): a function
            whose values combine across the ranks inside it (a whole
            training step).
        options: Options of `jax.jit` (e.g. ``donate_argnums``).
    """

    _numbers = itertools.count()

    def __init__(self, function: Callable, name: str, over_ranks: bool = False, **options: Any) -> None:
        @functools.wraps(function)
        def named(*args):
            return function(*args)

        named.__name__ = f"{name}_{next(self._numbers)}"
        self.module = f"jit_{named.__name__}"
        self._over_ranks = (
            OverRanks(named, options.get("static_argnums", ()))
            if over_ranks and JaxParallelBackend.world() > 1
            else None
        )
        self.jitted = jax.jit(named if self._over_ranks is None else self._over_ranks, **options)

    def __call__(self, *args):
        if self._over_ranks is not None:
            args = self._over_ranks.over_ranks(args)
        trace = JaxTrace.running
        if trace is not None and self.module not in trace.programs:
            trace.programs[self.module] = XlaProgram.from_text(self.jitted.lower(*args).compile().as_text())
        results = self.jitted(*args)
        return results if self._over_ranks is None else self._over_ranks.own(results)


class JaxTrace(DeviceTrace):
    """`jax.profiler` (without tracing Python) writing a trace file, read
    when the context closes. Kernels are attributed by the scopes of the
    host thread when they were launched and, in a `JaxProgram`, by the
    scopes of their instruction; kernels of an XLA command buffer (a CUDA
    graph) are matched to instructions by name."""

    def __init__(self) -> None:
        super().__init__()
        #: The compiled programs called in the trace, by module name.
        self.programs: dict[str, XlaProgram] = {}
        self._directory: tempfile.TemporaryDirectory | None = None

    def _start(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        options = jax.profiler.ProfileOptions()
        options.python_tracer_level = 0
        options.host_tracer_level = 2
        jax.profiler.start_trace(self._directory.name, create_perfetto_trace=True, profiler_options=options)

    def _stop(self) -> None:
        jax.profiler.stop_trace()
        try:
            (path,) = Path(self._directory.name).glob("**/perfetto_trace.json.gz")
            with gzip.open(path, "rt") as file:
                self.events = self._events(json.load(file)["traceEvents"])
        finally:
            self._directory.cleanup()

    def _events(self, raw: list[dict]) -> list[Event]:
        processes = {e["pid"]: e["args"]["name"] for e in raw if e.get("ph") == "M" and e.get("name") == "process_name"}
        threads = {(e["pid"], e["tid"]): e["args"]["name"] for e in raw
                   if e.get("ph") == "M" and e.get("name") == "thread_name"}
        spans = [e for e in raw if e.get("ph") == "X"]
        if not spans:
            return []
        origin = min(e["ts"] for e in spans)
        host, device = [], []
        for e in spans:
            process = processes.get(e["pid"], "")
            lane = e["tid"] if process.startswith("/host") else threads.get((e["pid"], e["tid"]), str(e["tid"]))
            span = Span(lane, _name_of(e), (e["ts"] - origin) * 1e-6, (e["ts"] + e["dur"] - origin) * 1e-6,
                        e.get("args", {}))
            (host if process.startswith("/host") else device).append(span)
        return events_of(host, device, self.programs)


def _name_of(event: dict) -> str:
    """The name of a trace event; for a scope its whole text: jaxlib
    splits an annotation ``a:b`` whose ``b`` is a plain word into the name
    ``b`` and the ``long_name`` ``a:b``."""
    long_name = event.get("args", {}).get("long_name")
    return long_name if long_name is not None and Scope.parse(long_name) is not None else event["name"]


class JaxProfileBackend(ProfileBackend[jax.Array]):
    """JAX cannot reset its peak memory: it is the peak since the start."""

    @staticmethod
    def wait(values: list[jax.Array]) -> None:
        jax.block_until_ready(values)

    @staticmethod
    def memory(device: Device) -> MemoryStats | None:
        if not isinstance(device, CUDA):
            return None
        stats = get_jax_device(device).memory_stats()
        if stats is None:
            return None
        return MemoryStats(stats["bytes_in_use"], stats["peak_bytes_in_use"])

    @staticmethod
    def reset_peak(device: Device) -> bool:
        return False

    @staticmethod
    def _scope(scope: Scope) -> contextlib.AbstractContextManager:
        """`jax.named_scope` (names in compiled programs) and a
        `TraceAnnotation` (on the host)."""
        # a name scope while JAX traces (`jit`, `grad`)
        names = None if trace_state_clean() else jax.named_scope(scope.text)
        return NamedScope(jax.profiler.TraceAnnotation(scope.text), names)

    @staticmethod
    def _annotation(text: str) -> contextlib.AbstractContextManager:
        return jax.profiler.TraceAnnotation(text)

    @staticmethod
    def trace(device: Device) -> JaxTrace:
        return JaxTrace()

    @staticmethod
    def is_out_of_memory(error: BaseException) -> bool:
        return isinstance(error, jax.errors.JaxRuntimeError) and "RESOURCE_EXHAUSTED" in str(error)

    @staticmethod
    def environment(device: Device) -> dict[str, str]:
        found = {"jax": jax.__version__, "jaxlib": jaxlib.__version__}
        if isinstance(device, CUDA):
            found["device"] = get_jax_device(device).device_kind
        return found

