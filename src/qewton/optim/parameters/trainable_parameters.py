from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Iterator, Iterable
from contextlib import ExitStack, contextmanager
from typing import Any


class _TrainableParameterBase(ABC):

    @abstractmethod
    def __iter__(self) -> Iterator[TrainableParameters]:
        pass

    @property
    @abstractmethod
    def empty(self) -> bool:
        pass

    def values(self) -> list[Any]:
        """The parameter values, one per node, in the order of iteration."""
        return [group.parameters for group in self]

    @contextmanager
    def bound(self, values: list[Any]) -> Iterator[None]:
        """Inside, the nodes compute with `values` (in the order of
        :meth:`values`) instead of their own parameters, e.g. with values
        a backend differentiates; afterwards their own are restored."""
        with ExitStack() as stack:
            for group, value in zip(self, values):
                stack.enter_context(group.node.bound_to(value))
            yield

    def assign(self, values: list[Any]) -> None:
        """The nodes' parameters become `values` (in the order of
        :meth:`values`), e.g. those after an optimization step."""
        for group, value in zip(self, values, strict=True):
            group.assign_value(value)

    def combine(self, other: _TrainableParameterBase):
        return TrainableParametersCollection(self, other)

    def __add__(self, other):
        return self.combine(other)

    @abstractmethod
    def update_option(self, key, value):
        pass


class TrainableParameters(_TrainableParameterBase):
    """A class to represent trainable parameters of a node."""

    def __init__(self, node, parameters, **kwargs):
        self._node = node
        self._parameters = parameters
        self._options = kwargs

    @classmethod
    def create_empty(cls, node) -> TrainableParameters:
        return cls(node, None)

    @property
    def empty(self) -> bool:
        return self._parameters is None

    @property
    def node(self):
        """The node the parameters belong to."""
        return self._node

    @property
    def node_id(self) -> int:
        return self._node.node_id

    @property
    def parameters(self):
        return self._parameters

    @property
    def options(self):
        return self._options

    def __iter__(self) -> Iterator[TrainableParameters]:
        yield self

    def update_option(self, key, value):
        self.options[key] = value

    def assign_value(self, value) -> None:
        """The node's parameter becomes `value`."""
        self._parameters = value
        self._node.set_trainable_parameter(self)


class TrainableParametersCollection(_TrainableParameterBase):

    def __init__(self, *groups: _TrainableParameterBase):
        self._groups: list[TrainableParameters] = []
        self.extend(groups)

    def add(self, param: TrainableParameters):
        if param.empty or param.node_id in [p.node_id for p in self._groups]:
            return

        self._groups.append(param)

    def extend(self, groups: _TrainableParameterBase | Iterable[_TrainableParameterBase]):
        if isinstance(groups, _TrainableParameterBase):
            groups = (groups,)

        for g in groups:
            if isinstance(g, TrainableParametersCollection):
                for param in g:
                    self.extend(param)
            elif isinstance(g, TrainableParameters):
                self.add(g)

    def __iter__(self) -> Iterator[TrainableParameters]:
        return iter(self._groups)

    @property
    def empty(self) -> bool:
        return len(self._groups) == 0

    @property
    def parameters(self):
        return self._groups

    def update_option(self, key, value):
        for p in self.parameters:
            p.update_option(key, value)
