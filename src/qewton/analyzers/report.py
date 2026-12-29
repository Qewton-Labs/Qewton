"""The result of measuring a run, with the machine and settings it ran on."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from qewton.backends.precision import Float32Precision
from qewton.backends.selection import deterministic, float32_precision, name_of
from qewton.config.devices import Device
from qewton.config.saving.saving import Serializable


class Environment(Serializable):
    """The machine and settings a run was measured on; measurements are
    comparable only on the same machine with the same settings.

    Args:
        backend: The name of the backend (e.g. ``"torch"``), None if the run
            computed no backend values.
        device: The device the run computed on, e.g. ``"CUDA(index=0)"``.
        libraries: The backend's libraries and the device model
            (`ProfileBackend.environment`).
        host: The model of the host's processor.
        system: The operating system.
        python: The Python version.
        float32_precision: The precision of float32 matrix products.
        deterministic: Whether the backends computed deterministically.
    """

    def __init__(
        self,
        backend: str | None,
        device: str | None,
        libraries: dict[str, str],
        host: str,
        system: str,
        python: str,
        float32_precision: Float32Precision,
        deterministic: bool,
    ) -> None:
        self.backend = backend
        self.device = device
        self.libraries = libraries
        self.host = host
        self.system = system
        self.python = python
        self.float32_precision = float32_precision
        self.deterministic = deterministic

    @classmethod
    def of(cls, backend: type | None, device: Device | None) -> Environment:
        """The environment of the running process, computing with `backend`
        on `device`."""
        return cls(
            backend=None if backend is None else name_of(backend),
            device=None if device is None else repr(device),
            libraries={} if backend is None else backend.profile.environment(device),
            host=_processor(),
            system=platform.platform(),
            python=platform.python_version(),
            float32_precision=float32_precision(),
            deterministic=deterministic(),
        )

    def hardware(self) -> dict[str, str | None]:
        """The host's processor and the device's model (or the device, e.g.
        ``"CPU()"``): measurements on other hardware are not comparable."""
        return {"host": self.host, "device": self.libraries.get("device", self.device)}

    def describe(self) -> dict[str, Any]:
        """The environment as one flat mapping, e.g. for a table."""
        return {
            "backend": self.backend,
            "device": self.device,
            **self.libraries,
            "host": self.host,
            "system": self.system,
            "python": self.python,
            "float32_precision": self.float32_precision.name,
            "deterministic": self.deterministic,
        }


def _processor() -> str:
    """The model name of the host's processor."""
    cpuinfo = Path("/proc/cpuinfo")
    if sys.platform.startswith("linux") and cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


class ResourceReport(Serializable):
    """What measuring one run gave: a table per measurement and the
    environment it ran on. Saved and loaded with :func:`qewton.save` and
    :func:`qewton.load`.

    Args:
        label: The name of the run, e.g. of the method it computed.
        environment: The machine and settings of the run.
        tables: The rows of each measurement, by its name
            (`Measurement.name`).
        accuracy: The accuracy of the method the run computed, given by the
            user (e.g. its error against a reference), to weigh against its
            time.
        parameters: The columns of the swept values in the tables of a
            sweep (e.g. ``("batch_size", "hidden_neurons")``); empty for
            another run.
        out_of_memory: The combinations of values of a sweep that ran out
            of device memory (no rows), e.g. ``[{"batch_size": 65536}]``.
    """

    def __init__(
        self,
        label: str,
        environment: Environment,
        tables: dict[str, list[dict[str, Any]]],
        accuracy: float | None = None,
        parameters: tuple[str, ...] = (),
        out_of_memory: list[dict[str, Any]] | None = None,
    ) -> None:
        self.label = label
        self.environment = environment
        self.tables = tables
        self.accuracy = accuracy
        self.parameters = tuple(parameters)
        self.out_of_memory = list(out_of_memory or [])

    @classmethod
    def joined(cls, reports: list[ResourceReport], label: str = "") -> ResourceReport:
        """One report of the reports of one run, e.g. of the callbacks of a
        training (each measures one quantity and has its own report).

        Raises:
            ValueError: If the reports ran in different environments or
                hold the table of one measurement twice.
        """
        environments = {tuple(sorted(r.environment.describe().items(), key=str)) for r in reports}
        if len(environments) > 1:
            raise ValueError("The reports ran in different environments; they are not of one run.")
        names = [name for report in reports for name in report.tables]
        if len(set(names)) < len(names):
            raise ValueError(f"The reports hold a measurement twice: {sorted(names)}.")
        first = reports[0]
        tables = {name: rows for report in reports for name, rows in report.tables.items()}
        return cls(label, first.environment, tables, first.accuracy, first.parameters, first.out_of_memory)

    def table(self, measurement: type) -> pd.DataFrame:
        """The rows of `measurement` (a `Measurement` class, e.g. `Timing`).

        Raises:
            KeyError: If the run was not measured with it.
        """
        if measurement.name not in self.tables:
            measured = ", ".join(sorted(self.tables)) or "nothing"
            raise KeyError(f"The run {self.label!r} was not measured with {measurement.__name__} (measured: {measured}).")
        return pd.DataFrame(self.tables[measurement.name])
