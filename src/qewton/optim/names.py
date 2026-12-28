"""Names under which results are recorded and shown."""

from collections.abc import Iterable


def unique_names(names: Iterable[str]) -> list[str]:
    """`names` made different from each other: one that an earlier one has
    gets an index (``"PDE"``, ``"PDE_2"``, ...)."""
    unique: dict[str, None] = {}
    for name in names:
        candidate, index = name, 2
        while candidate in unique:
            candidate, index = f"{name}_{index}", index + 1
        unique[candidate] = None
    return list(unique)
