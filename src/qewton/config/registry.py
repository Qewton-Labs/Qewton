"""Registered: base class for families of classes that register on definition.

A family is a direct subclass that holds the registry:

    class Approach(Registered):
        registry: ClassVar[dict[str, type[Approach]]] = {}

Every further subclass is registered under its class name when it is defined, after
`_validate` checks it. `register=False` keeps a class out, e.g. a base class that
subclasses fill in:

    class NeuralApproach(Approach, register=False): ...

A class registered again under its name from the same module (a re-run notebook
cell) replaces the earlier one. A subclass of a registered class replaces that
class, so a built-in member is extended by subclassing it. A different class of a
taken name from another module is refused with a TypeError.
"""

from __future__ import annotations

from typing import ClassVar


class Registered:
    """Base of self-registering class families; see the module docstring."""

    registry: ClassVar[dict[str, type]]

    def __init_subclass__(cls, register: bool = True, **kwargs):
        super().__init_subclass__(**kwargs)
        if "registry" in vars(cls) or not register:
            return
        registry = cls.registry
        taken = registry.get(cls.__name__)
        if (
            taken is not None
            and taken.__module__ != cls.__module__
            and not issubclass(cls, taken)
        ):
            raise TypeError(
                f"{cls.__name__} is already registered from {taken.__module__}; "
                "give the class another name, or subclass it to replace it."
            )
        replaced = {
            name
            for name, other in registry.items()
            if name == cls.__name__ or (other is not cls and issubclass(cls, other))
        }
        cls._validate({k: v for k, v in registry.items() if k not in replaced})
        for name in replaced:
            del registry[name]
        registry[cls.__name__] = cls

    @classmethod
    def _validate(cls, others: dict[str, type]) -> None:
        """Raise if this class cannot be registered next to `others`, the classes
        that stay registered. By default anything goes."""
