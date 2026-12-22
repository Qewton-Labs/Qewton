import numpy as np

from qewton.backends.parallel import ParallelBackend, ReduceOp


class NumpyParallelBackend(ParallelBackend[np.ndarray]):
    """NumPy runs in one process: a world of 1."""

    @staticmethod
    def start(rank: int, world: int, coordinator: str) -> None:
        if world != 1:
            raise ValueError(f"NumPyBackend runs in one process only, not in a world of {world}.")

    @staticmethod
    def stop() -> None:
        pass

    @staticmethod
    def rank() -> int:
        return 0

    @staticmethod
    def world() -> int:
        return 1

    @staticmethod
    def all_reduce(x: np.ndarray, op: ReduceOp = "sum") -> np.ndarray:
        return x

    @staticmethod
    def all_gather(x: np.ndarray, axis: int = 0) -> np.ndarray:
        return x

    @staticmethod
    def broadcast(x: np.ndarray, root: int = 0) -> np.ndarray:
        return x
