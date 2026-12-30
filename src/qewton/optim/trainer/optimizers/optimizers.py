from typing import Any

from qewton.backends.base import DeepLearningBackend


class Optimizer:
    """
    Base class for all optimizers.

    An optimizer describes how parameters are optimized, in every deep
    learning backend; it is built for the backend of the parameters when
    its optimization phase starts (see
    :class:`~qewton.optim.trainer.training_controllers.OptimizationPhase`).
    """

    def build_optimizer(self, backend: type[DeepLearningBackend]):
        """
        The optimizer of `backend` this optimizer describes.
        Raises:
            NotImplementedError: This method must be implemented by subclasses.
        """
        raise NotImplementedError("Optimizers are implemented via subclasses.")

    def __call__(self, backend: type[DeepLearningBackend], *args: Any, **kwds: Any) -> Any:
        """
        The optimizer object of `backend` for the arguments, e.g. the
        parameters and the learning rate.
        """
        return self.build_optimizer(backend)(*args, **kwds)


class Adam(Optimizer):
    """
    Adam optimizer implementation for various backends.
    """

    def build_optimizer(self, backend: type[DeepLearningBackend]):
        """
        The Adam optimizer of `backend`.
        """
        return backend.optim.adam


class SGD(Optimizer):
    """
    Stochastic Gradient Descent (SGD) optimizer implementation for various backends.
    """

    def build_optimizer(self, backend: type[DeepLearningBackend]):
        """
        The SGD optimizer of `backend`.
        """
        return backend.optim.sgd


class LBFGS(Optimizer):
    """
    L-BFGS optimizer implementation.
    """

    def build_optimizer(self, backend: type[DeepLearningBackend]):
        """
        The L-BFGS optimizer of `backend`.
        """
        return backend.optim.lbfgs
