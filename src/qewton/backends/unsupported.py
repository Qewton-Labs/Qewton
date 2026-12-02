"""Ops of a protocol that a backend does not provide."""

from __future__ import annotations

from typing import Any, NoReturn


class Unsupported:
    """Declares in a part of a backend (e.g. its math backend) that an op of
    the protocol is not provided:

    ```python
    class TorchMathBackend(MathBackend[torch.Tensor]):
        bartlett = Unsupported()
    ```

    Calling the op raises `ValueError` naming the backend part and the op;
    `unsupported_ops()` of the part lists every such declaration.
    """

    def __set_name__(self, owner: type, name: str) -> None:
        self.owner_name = owner.__name__
        self.op = name

    def __get__(self, instance: Any, owner: type) -> Any:
        return self.raise_unsupported

    def raise_unsupported(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise ValueError(f"{self.owner_name} does not support '{self.op}'.")
