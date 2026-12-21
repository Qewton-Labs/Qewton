import datetime
import gc

import torch
import torch.distributed as dist

from qewton.backends.parallel import ParallelBackend, ReduceOp

_OPS = {"sum": dist.ReduceOp.SUM, "max": dist.ReduceOp.MAX, "min": dist.ReduceOp.MIN}


class TorchParallelBackend(ParallelBackend[torch.Tensor]):
    """`torch.distributed`: NCCL for values on the GPU, gloo for values on
    the CPU (also in a rank on a GPU, e.g. metrics on the host)."""

    @staticmethod
    def start(rank: int, world: int, coordinator: str) -> None:
        on_gpu = torch.cuda.is_available()
        dist.init_process_group(
            "cpu:gloo,cuda:nccl" if on_gpu else "gloo",
            init_method=f"tcp://{coordinator}",
            rank=rank,
            world_size=world,
            timeout=datetime.timedelta(minutes=10),
            # NCCL connects at once on the rank's GPU instead of at the first collective
            device_id=torch.device("cuda", 0) if on_gpu else None,
        )

    @staticmethod
    def stop() -> None:
        """Ends the process group. NCCL cannot end while CUDA graphs that
        recorded its work live (a training step compiled over the ranks):
        objects nothing reaches anymore are collected first, and objects
        holding such a step (a trainer) are to be released before."""
        if dist.is_initialized():
            gc.collect()
            dist.destroy_process_group()

    @staticmethod
    def rank() -> int:
        return dist.get_rank() if dist.is_initialized() else 0

    @staticmethod
    def world() -> int:
        return dist.get_world_size() if dist.is_initialized() else 1

    @staticmethod
    def all_reduce(x: torch.Tensor, op: ReduceOp = "sum") -> torch.Tensor:
        if not dist.is_initialized():
            return x
        combined = x.clone()
        dist.all_reduce(combined, _OPS[op])
        return combined

    @staticmethod
    def all_gather(x: torch.Tensor, axis: int = 0) -> torch.Tensor:
        if not dist.is_initialized():
            return x
        parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, x.contiguous())
        return torch.cat(parts, dim=axis)

    @staticmethod
    def broadcast(x: torch.Tensor, root: int = 0) -> torch.Tensor:
        if not dist.is_initialized():
            return x
        sent = x.clone()
        dist.broadcast(sent, root)
        return sent
