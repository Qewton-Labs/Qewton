"""A set that keeps the order its elements were added in."""

from collections.abc import Hashable, Iterable, Iterator, MutableSet
from typing import Generic, TypeVar

from qewton.config.saving.saving import Serializable

T = TypeVar("T", bound=Hashable)


class OrderedSet(MutableSet, Serializable, Generic[T]):
    """A set that iterates in the order its elements were added.

    A graph keeps its nodes in one: what follows from their order (the
    order of the trainable parameters, and with it the rounding of an
    optimizer that sums over all of them, such as L-BFGS) is then the same
    in every run, not that of the nodes' addresses in memory. It is saved
    with its order (its elements as the keys of a dict).
    """

    def __init__(self, items: Iterable[T] = ()):
        self._items: dict[T, None] = dict.fromkeys(items)

    def __contains__(self, item: object) -> bool:
        return item in self._items

    def __iter__(self) -> Iterator[T]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def add(self, value: T) -> None:
        self._items[value] = None

    def discard(self, value: T) -> None:
        self._items.pop(value, None)

    def update(self, *others: Iterable[T]) -> None:
        for other in others:
            self._items.update(dict.fromkeys(other))

    def copy(self) -> "OrderedSet[T]":
        return OrderedSet(self._items)

    def __repr__(self) -> str:
        return f"OrderedSet({list(self._items)!r})"
