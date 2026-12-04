"""Finding: the base of the typed results of the classification.

A finding is a record (the PDE type of an equation, the kind of a condition, a
condition count, ...) with typed fields for code to read. Every finding also offers
one display interface, which reports use:

- `subject`: what it is about (a constraint, an unknown, a set, a label);
- `value`: what was found, e.g. a `PdeType`;
- `why`: a sentence saying how it was found;
- `constraints`: the indices of the normalized constraints it was read from.

A record defines `subject`, `value` and `constraints` as properties of its typed
fields. Code that needs one kind of finding selects it by its type or its fields,
e.g. `count.scope is CountScope.INITIAL`.
"""

from __future__ import annotations

from enum import Enum


class Finding:
    """Base of the findings; see the module docstring for what each one offers."""

    subject: object
    value: object
    why: str
    constraints: tuple[int, ...]

    def __str__(self) -> str:
        value = self.value.value if isinstance(self.value, Enum) else self.value
        return f"{self.subject}: {value}  ({self.why})"
