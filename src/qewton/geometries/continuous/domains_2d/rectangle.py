from qewton.config.variables import Variable
from qewton.geometries.continuous.domains_2d.parallelogram import Parallelogram
from qewton.backends.base import TensorType, ComputingBackend
from qewton.backends.selection import backend_or_in_use


class Rectangle(Parallelogram[TensorType]):
    """Class for rectangles represented by origin, width and height.

    Args:
        variable (Variable): The variable associated with the rectangle, must be 2D.
        origin (list[float] | tuple[float, float]):
            The origin of the rectangle (lower left corner).
        width (float): The width of the rectangle.
        height (float): The height of the rectangle.
        backend (type[ComputingBackend[TensorType]], optional): What backend the node
            should use for computations, etc. Defaults to the backend in use.
    """

    def __init__(
        self,
        variable: Variable,
        origin: list[float] | tuple[float, float],
        width: float,
        height: float,
        backend: type[ComputingBackend[TensorType]] | None = None,
        name: str | None = None,
    ):
        backend = backend_or_in_use(backend)
        corner_1 = [origin[0] + width, origin[1]]
        corner_2 = [origin[0], origin[1] + height]
        super().__init__(variable, origin, corner_1, corner_2, backend=backend, name=name)
