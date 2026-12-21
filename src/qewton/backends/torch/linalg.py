import torch

from qewton.backends.linalg import LinAlgBackend


class TorchLinAlgBackend(LinAlgBackend[torch.Tensor]):

    @staticmethod
    def svd(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.svd(x)

    @staticmethod
    def pca(x: torch.Tensor, q=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        U, S, Vh = torch.linalg.svd(x, full_matrices=False)
        return U[:, :q], S[:q], Vh.mT[:, :q]

    @staticmethod
    def norm(x: torch.Tensor, order=None, axis=None, keepdims=False) -> torch.Tensor:
        return torch.linalg.norm(x, ord=order, dim=axis, keepdim=keepdims)

    @staticmethod
    def det(x: torch.Tensor) -> torch.Tensor:
        return torch.linalg.det(x)

    @staticmethod
    def inv(x: torch.Tensor) -> torch.Tensor:
        return torch.linalg.inv(x)
