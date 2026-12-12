"""The types of a library for Qewton's dtypes."""

from __future__ import annotations

from typing import Any

from qewton.config import dtypes as qd


class DTypeTable:
    """The types of one backend's library for Qewton's element dtypes
    (`Float32`, `Int64`, `Bool`, ...).

    Qewton code names dtypes by these markers; a backend translates them
    with `native` wherever it calls its library, and reads the dtype of a
    tensor back with `qewton`. A dtype without a type in the library is
    not supported: using it raises `ValueError`.

    Args:
        backend_name: The name of the backend, for error messages.
        types: The library type of every supported element dtype.

    Raises:
        ValueError: If a key is no element dtype of `qewton.config.dtypes`.
    """

    def __init__(self, backend_name: str, types: dict[Any, Any]) -> None:
        unknown = [key for key in types if not _is_element_dtype(key)]
        if unknown:
            raise ValueError(f"{backend_name}: {unknown} are no element dtypes of qewton.config.dtypes.")
        self.backend_name = backend_name
        self._types = dict(types)

    def supports(self, dtype: Any) -> bool:
        """Whether the library has a type for the element dtype."""
        return dtype in self._types

    def native(self, dtype: Any, default: Any = None) -> Any:
        """The library type for `dtype`.

        Args:
            dtype: An element dtype; `Number` or None (no specific type, the
                library chooses); or already a type of the library (e.g. the
                dtype of one of its tensors).
            default: What `Number` and None give, e.g. the library's
                float32 for a factory, which makes float32 where no dtype is
                given, in every backend.

        Returns:
            The library type, or `default` for `Number` and None.

        Raises:
            ValueError: If `dtype` is an element dtype the library has no
                type for, or none of the above.
        """
        if dtype is None or dtype is qd.Number:
            return default
        if _is_element_dtype(dtype):
            if dtype not in self._types:
                raise ValueError(f"{self.backend_name} does not support the dtype {dtype.__name__}.")
            return self._types[dtype]
        if any(dtype == native for native in self._types.values()):
            return dtype
        raise ValueError(f"{dtype!r} is neither a Qewton dtype nor a dtype of {self.backend_name}.")

    def qewton(self, native: Any) -> Any:
        """The element dtype of a library type, e.g. of a tensor's dtype.

        Raises:
            ValueError: If the library type has no element dtype.
        """
        for dtype, library_type in self._types.items():
            if library_type == native:
                return dtype
        raise ValueError(f"{self.backend_name} has no Qewton dtype for {native}.")


def _is_element_dtype(value: Any) -> bool:
    return any(value is dtype for dtype in qd.ELEMENT_DTYPES)
