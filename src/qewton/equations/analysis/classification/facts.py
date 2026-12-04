"""Findings: results of the analysis, each with the rule and the reason behind it.

A `Finding` is a typed record (the PDE type of an equation, the kind of a condition, a
condition count, ...) with typed fields for code to read. Every finding also offers
one display interface, which reports and suggestions use:

- `rule`: what kind of finding it is, a `FindingKind`;
- `subject`: what it is about (a constraint, an unknown, a set, a label);
- `value`: what was found, e.g. a `PdeType`;
- `why`: a sentence saying how it was found;
- `constraints`: the indices of the normalized constraints it was read from.

A record defines `subject`, `value` and `constraints` as properties of its typed
fields. `Fact` is the generic finding for anything without a record of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class FindingKind(str, Enum):
    """What a finding is about; its `rule`. A string enum, so it compares equal to
    its value."""

    PDE_TYPE = "pde_type"
    RELATION = "relation"
    BLOCK_TYPE = "block_type"
    CONDITION = "condition"
    BOUNDARY_COUNT = "boundary_count"
    INTERFACE_COUNT = "interface_count"
    INITIAL_COUNT = "initial_count"
    FUNCTION_SPACE = "function_space"
    BATCH_MODE = "batch_mode"
    TRAINING_MODE = "training_mode"
    SAMPLE_LAYOUT = "sample_layout"

    def __str__(self) -> str:
        return self.value


class Finding:
    """Base of the findings; see the module docstring for what each one offers."""

    rule: FindingKind
    subject: object
    value: object
    why: str
    constraints: tuple[int, ...]

    def __str__(self) -> str:
        value = self.value.value if isinstance(self.value, Enum) else self.value
        return f"{self.subject}: {value}  ({self.why})"


@dataclass(frozen=True)
class Fact(Finding):
    """A finding without a record of its own, e.g. the evidence of a suggestion."""

    rule: FindingKind
    subject: object
    value: object
    why: str
    constraints: tuple[int, ...] = ()

    __str__ = Finding.__str__
