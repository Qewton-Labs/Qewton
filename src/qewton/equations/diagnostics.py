"""Findings of the analysis: errors, warnings and notes.

Errors mean the problem is wrong as written. Warnings mean it is probably not what
was intended, or that the analysis had to guess. Infos report what was done for the
user, e.g. a time lifting.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum


class Severity(Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class Diagnostic:
    """One finding. `where` is the constraint, set or function it is about, if any."""

    severity: Severity
    message: str
    where: object | None = None

    def __str__(self) -> str:
        text = f"{self.severity.value}: {self.message}"
        return text if self.where is None else f"{text}  [{self.where}]"


def by_severity(diagnostics: Iterable[Diagnostic]) -> tuple[Diagnostic, ...]:
    """The diagnostics sorted errors first, then warnings, then infos; stable."""
    order = list(Severity)
    return tuple(sorted(diagnostics, key=lambda d: order.index(d.severity)))


def errors(diagnostics: tuple[Diagnostic, ...]) -> tuple[Diagnostic, ...]:
    """The errors among `diagnostics`."""
    return tuple(d for d in diagnostics if d.severity is Severity.ERROR)


def error(message: str, where: object | None = None) -> Diagnostic:
    """An error: the problem is wrong as written."""
    return Diagnostic(Severity.ERROR, message, where)


def warning(message: str, where: object | None = None) -> Diagnostic:
    """A warning: probably not what was intended, or a guess of the analysis."""
    return Diagnostic(Severity.WARNING, message, where)


def info(message: str, where: object | None = None) -> Diagnostic:
    """A note on what the analysis did, e.g. a time lifting."""
    return Diagnostic(Severity.INFO, message, where)
