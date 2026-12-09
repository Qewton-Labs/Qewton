import contextlib
import threading
import time
from collections.abc import Iterator

import numpy as np

from qewton.backends.profile import Attribution, DeviceTrace, Event, MemoryStats, ProfileBackend, Scope, ScopeIntervals
from qewton.config.devices import Device


class NumpyTrace(DeviceTrace):
    """The scopes on the host, timed by the host's clock: NumPy computes on
    the host, within its scopes."""

    #: The trace running now, if any.
    running: "NumpyTrace | None" = None

    def __init__(self) -> None:
        super().__init__()
        self._origin = 0.0
        self._thread = 0
        self._scopes: list[tuple[float, float, Scope]] = []

    def _start(self) -> None:
        if NumpyTrace.running is not None:
            raise RuntimeError("A NumPy trace is already running.")
        self._origin = time.perf_counter()
        self._thread = threading.get_ident()
        NumpyTrace.running = self

    def _stop(self) -> None:
        NumpyTrace.running = None
        intervals = ScopeIntervals()
        for start, end, scope in sorted(self._scopes, key=lambda item: (item[0], -item[1])):
            path = intervals.add(self._thread, start, end, scope)
            self.events.append(Event("host", False, scope.text, start, end, (Attribution(path),)))

    @contextlib.contextmanager
    def record(self, scope: Scope) -> Iterator[None]:
        """Records `scope` while the context is open; scopes of threads
        other than the one that started the trace are not recorded."""
        if threading.get_ident() != self._thread:
            yield
            return
        start = time.perf_counter() - self._origin
        try:
            yield
        finally:
            self._scopes.append((start, time.perf_counter() - self._origin, scope))


class NumpyProfileBackend(ProfileBackend[np.ndarray]):
    """NumPy computes on the CPU before a call returns and reports no
    memory; a trace times the scopes on the host."""

    @staticmethod
    def wait(values: list[np.ndarray]) -> None:
        pass

    @staticmethod
    def memory(device: Device) -> MemoryStats | None:
        return None

    @staticmethod
    def reset_peak(device: Device) -> bool:
        return False

    @staticmethod
    def _scope(scope: Scope) -> contextlib.AbstractContextManager:
        trace = NumpyTrace.running
        return contextlib.nullcontext() if trace is None else trace.record(scope)

    @staticmethod
    def trace(device: Device) -> NumpyTrace:
        return NumpyTrace()

    @staticmethod
    def is_out_of_memory(error: BaseException) -> bool:
        return isinstance(error, MemoryError)

    @staticmethod
    def environment(device: Device) -> dict[str, str]:
        return {"numpy": np.__version__}
