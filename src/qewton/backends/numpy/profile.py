import contextlib
import threading
import time
from collections.abc import Iterator

import numpy as np

from qewton.backends.profile import DeviceTrace, MemoryStats, ProfileBackend, Scope, ScopeIntervals
from qewton.config.devices import Device


class NumpyTrace(DeviceTrace):
    """The scopes on the host, timed by the host's clock: NumPy computes on
    the host, within its scopes."""

    def __init__(self) -> None:
        super().__init__()
        self._origin = 0.0
        self._thread = 0
        self._name = ""
        self._scopes: list[tuple[float, float, Scope]] = []

    def _start(self) -> None:
        self._origin = time.perf_counter()
        self._thread = threading.get_ident()
        self._name = threading.current_thread().name

    def _stop(self) -> None:
        intervals = ScopeIntervals(names={self._thread: self._name})
        for start, end, scope in sorted(self._scopes, key=lambda item: (item[0], -item[1])):
            self.events.append(intervals.event(self._thread, start, end, scope))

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
    def _annotation(text: str) -> contextlib.AbstractContextManager:
        # a NumPy trace records the scopes of one thread and no kernels
        return contextlib.nullcontext()

    @staticmethod
    def trace(device: Device) -> NumpyTrace:
        return NumpyTrace()

    @staticmethod
    def is_out_of_memory(error: BaseException) -> bool:
        return isinstance(error, MemoryError)

    @staticmethod
    def environment(device: Device) -> dict[str, str]:
        return {"numpy": np.__version__}
