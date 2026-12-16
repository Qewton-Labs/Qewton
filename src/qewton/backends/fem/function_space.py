from abc import abstractmethod
from enum import Enum
from typing import Any, ClassVar

from qewton.backends.base import Backend, TensorType


class FunctionSpaceType(str, Enum):
    """Backend-independent finite-element function-space families."""

    CG = "CG"
    DG = "DG"
    N1CURL = "N1curl"
    RT = "RT"


_FUNCTION_SPACE_ALIASES = {
    "cg": FunctionSpaceType.CG,
    "continuous": FunctionSpaceType.CG,
    "continuous_lagrange": FunctionSpaceType.CG,
    "lagrange": FunctionSpaceType.CG,
    "p": FunctionSpaceType.CG,
    "dg": FunctionSpaceType.DG,
    "discontinuous": FunctionSpaceType.DG,
    "discontinuous_lagrange": FunctionSpaceType.DG,
    "n1curl": FunctionSpaceType.N1CURL,
    "nedelec": FunctionSpaceType.N1CURL,
    "rt": FunctionSpaceType.RT,
    "raviart_thomas": FunctionSpaceType.RT,
}


def canonical_function_space_type(function_type: Any) -> FunctionSpaceType | None:
    """Return a canonical family for enums and commonly used legacy names."""
    if isinstance(function_type, FunctionSpaceType):
        return function_type
    if not isinstance(function_type, str):
        return None
    normalized = function_type.strip().lower().replace("-", "_").replace(" ", "_")
    return _FUNCTION_SPACE_ALIASES.get(normalized)


class FunctionSpaceBackend(Backend[TensorType], protocol=True):
    """A Backend that implements all operations related to function spaces."""

    function_space_names: ClassVar[dict[FunctionSpaceType, Any]] = {}

    @classmethod
    def backend_function_space_name(cls, function_type: Any) -> Any:
        """This backend's native name of a function-space family.

        A `FunctionSpaceType` or a known alias of one ("Lagrange", "DG", ...) maps
        to `function_space_names`, and raises NotImplementedError for a family the
        backend lacks. Anything else (a backend's own name or element object) is
        passed through unchanged.
        """
        canonical_type = canonical_function_space_type(function_type)
        if canonical_type is None:
            return function_type
        try:
            return cls.function_space_names[canonical_type]
        except KeyError as error:
            raise NotImplementedError(
                f"{cls.__name__} does not support the "
                f"{canonical_type.value} function-space family."
            ) from error

    # region FunctionSpaces
    @classmethod
    @abstractmethod
    def create_function_space(cls, mesh: Any, function_type: Any, order: int) -> Any:
        """A function space of the family `function_type` (a `FunctionSpaceType`,
        an alias of one, or a native name; see `backend_function_space_name`)."""

    @staticmethod
    @abstractmethod
    def create_test_function(function_space: Any) -> Any:
        pass

    @staticmethod
    @abstractmethod
    def create_trial_function(function_space: Any) -> Any:
        pass

    @staticmethod
    @abstractmethod
    def create_function(function_space: Any) -> Any:
        pass

    @staticmethod
    @abstractmethod
    def create_constant(value: Any, mesh: Any) -> Any:
        pass

    @staticmethod
    @abstractmethod
    def set_constant_value(constant: Any, value: Any) -> None:
        pass

    # endregion
    # region Function manipulation/evaluation

    @staticmethod
    @abstractmethod
    def set_function_dofs(function: Any, values: Any) -> None:
        pass

    @staticmethod
    @abstractmethod
    def get_function_value(function: Any, x: Any) -> Any:
        pass

    @staticmethod
    @abstractmethod
    def get_function_dofs(function: Any) -> Any:
        pass

    @staticmethod
    @abstractmethod
    def get_function_on_mesh_vertices(function: Any, mesh: Any) -> Any:
        pass

    # endregion
