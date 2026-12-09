import torch

from qewton.backends.profile import MemoryStats, ProfileBackend
from qewton.backends.torch.device import get_torch_device
from qewton.config.devices import CUDA, Device


class TorchProfileBackend(ProfileBackend[torch.Tensor]):
    """Memory is that of torch's CUDA caching allocator held by tensors
    (`memory_allocated`), not the blocks it keeps for reuse."""

    @staticmethod
    def wait(values: list[torch.Tensor]) -> None:
        for device in {value.device for value in values if value.device.type == "cuda"}:
            torch.cuda.synchronize(device)

    @staticmethod
    def memory(device: Device) -> MemoryStats | None:
        if not isinstance(device, CUDA):
            return None
        target = get_torch_device(device)
        return MemoryStats(torch.cuda.memory_allocated(target), torch.cuda.max_memory_allocated(target))

    @staticmethod
    def reset_peak(device: Device) -> bool:
        if not isinstance(device, CUDA):
            return False
        torch.cuda.reset_peak_memory_stats(get_torch_device(device))
        return True

    @staticmethod
    def is_out_of_memory(error: BaseException) -> bool:
        return isinstance(error, torch.OutOfMemoryError)

    @staticmethod
    def environment(device: Device) -> dict[str, str]:
        found = {"torch": torch.__version__}
        if isinstance(device, CUDA):
            found["cuda"] = str(torch.version.cuda)
            found["device"] = torch.cuda.get_device_name(get_torch_device(device))
        return found
