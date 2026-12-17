import torch

from qewton.backends.torch.device import get_torch_device
from qewton.backends.transfer import CompletedTransfer, Transfer, TransferBackend
from qewton.config.devices import Device


class TorchTransfer(Transfer[torch.Tensor]):
    """Values copied from page-locked host memory on a stream of their own,
    so the copy runs while the current stream computes."""

    def __init__(self, values: list[torch.Tensor], copied: torch.cuda.Event):
        self._values = values
        self._copied = copied

    def result(self) -> list[torch.Tensor]:
        stream = torch.cuda.current_stream(self._values[0].device)
        stream.wait_event(self._copied)
        for value in self._values:
            # allocated on the copy stream, used and freed on this one
            value.record_stream(stream)
        return self._values


class TorchTransferBackend(TransferBackend[torch.Tensor]):
    """Values on the host are copied asynchronously to a GPU; all others are
    moved at once.

    The page-locked host buffers come from torch's caching host allocator,
    which reuses a buffer only once its copy is done."""

    @staticmethod
    def start(values: list[torch.Tensor], device: Device | str) -> Transfer[torch.Tensor]:
        target = torch.device(get_torch_device(device))
        if target.type != "cuda" or any(value.device.type != "cpu" for value in values):
            return CompletedTransfer([value.to(target) for value in values])
        stream = torch.cuda.Stream(target)
        # a view whose elements share memory (e.g. broadcast with expand)
        # cannot be pinned; the copy on the device is dense anyway
        pinned = [value.contiguous().pin_memory() for value in values]
        with torch.cuda.stream(stream):
            moved = [value.to(target, non_blocking=True) for value in pinned]
        copied = torch.cuda.Event()
        copied.record(stream)
        return TorchTransfer(moved, copied)
