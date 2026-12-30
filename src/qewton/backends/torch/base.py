import contextlib
import importlib.util
import os
import sys
import warnings
from pathlib import Path
import torch

# Triton (loaded by torch for compiling, e.g. when the first optimizer is
# created) and TensorFlow both carry LLVM; Triton's native library binds to
# TensorFlow's copy if that was loaded first, and the process crashes. Its
# native library is loaded with its own symbols first (RTLD_DEEPBIND), in
# any import order.
if "triton" not in sys.modules and importlib.util.find_spec("triton") is not None:
    _flags = sys.getdlopenflags()
    sys.setdlopenflags(_flags | os.RTLD_DEEPBIND)
    try:
        import triton._C.libtriton  # noqa: F401
    finally:
        sys.setdlopenflags(_flags)
    import triton  # noqa: F401

from qewton.backends.torch.device import get_torch_device
from qewton.config.devices import Device, cpu, cuda
from qewton.backends.torch.dtypes import DTYPES
from qewton.config.dtypes import Float32
from qewton.backends.base import DeepLearningBackend
from qewton.backends.precision import Float32Precision
from qewton.backends.selection import register_backend
from qewton.backends.torch.grad import TorchGradBackend
from qewton.backends.torch.nn import TorchNNBackend
from qewton.backends.torch.optim import TorchOptimBackend
from qewton.backends.torch.linalg import TorchLinAlgBackend
from qewton.backends.torch.param import TorchParameterBackend
from qewton.backends.torch.math import TorchMathBackend
from qewton.backends.torch.random import TorchRandomBackend
from qewton.backends.torch.transfer import TorchTransferBackend
from qewton.backends.torch.profile import TorchProfileBackend
from qewton.backends.torch.parallel import TorchParallelBackend


class TorchExchange:
    """A tensor of torch handed to another library with DLPack.

    The memory is dense (TensorFlow takes no other strides) and its
    computations are finished, for libraries that pass no stream to wait
    on (TensorFlow). torch exports a tensor on a GPU only while that GPU is
    its current device, which another library may have changed (TensorFlow
    makes its last GPU current).
    """

    def __init__(self, data: torch.Tensor):
        self.data = data.detach().contiguous()
        if self.data.is_cuda:
            torch.cuda.current_stream(self.data.device).synchronize()

    def __dlpack__(self, stream=None, **kwargs):
        with torch.cuda.device(self.data.device) if self.data.is_cuda else contextlib.nullcontext():
            return self.data.__dlpack__(stream=stream, **kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.data.__dlpack_device__()


class TorchBackend(DeepLearningBackend[torch.Tensor]):
    """
    The Backend that implements all functionalities in PyTorch.
    """

    math = TorchMathBackend
    nn = TorchNNBackend
    grad = TorchGradBackend
    optim = TorchOptimBackend
    linalg = TorchLinAlgBackend
    param = TorchParameterBackend
    random = TorchRandomBackend
    transfer = TorchTransferBackend
    profile = TorchProfileBackend
    parallel = TorchParallelBackend

    default_dtype = torch.Tensor

    dtypes = DTYPES

    @classmethod
    def to(cls, data: torch.Tensor, device):
        return data.to(cls.get_device(device))

    @classmethod
    def exchanged(cls, data: torch.Tensor) -> "TorchExchange":
        return TorchExchange(data)

    @classmethod
    def from_exchanged(cls, exchanged) -> torch.Tensor:
        return torch.from_dlpack(exchanged)

    @classmethod
    def copy(cls, data: torch.Tensor) -> torch.Tensor:
        return data.detach().clone()

    @classmethod
    def move_to_same_device(cls, data, reference) -> torch.Tensor:
        if isinstance(reference, torch.Tensor):
            return data.to(reference.device)
        return data

    @classmethod
    def from_numpy(cls, data, dtype=Float32):
        return torch.from_numpy(data).to(DTYPES.native(dtype))

    @classmethod
    def get_device(cls, device: Device):
        return get_torch_device(device)

    @classmethod
    def available_devices(cls) -> list[Device]:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return [cpu, *(cuda(i) for i in range(count))]

    @classmethod
    def apply_float32_precision(cls, precision: Float32Precision) -> None:
        tf32 = precision is Float32Precision.TF32
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32

    @classmethod
    def apply_cpu_threads(cls, threads: int) -> None:
        """The threads of operations on the CPU (`torch.set_num_threads`,
        also OpenMP and MKL); changeable at any time."""
        torch.set_num_threads(threads)

    #: The cuBLAS workspace setting deterministic matrix products need.
    _CUBLAS_WORKSPACES = (":4096:8", ":16:8")

    @classmethod
    def apply_determinism(cls, deterministic: bool) -> None:
        """`torch.use_deterministic_algorithms` and deterministic cuDNN;
        cuBLAS needs `CUBLAS_WORKSPACE_CONFIG` before CUDA starts."""
        if deterministic and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in cls._CUBLAS_WORKSPACES:
            if torch.cuda.is_initialized():
                warnings.warn(
                    "Deterministic computing was switched on after CUDA started; cuBLAS may "
                    "still compute non-deterministically. Call set_deterministic before the "
                    "first computation on the GPU, or set CUBLAS_WORKSPACE_CONFIG=:4096:8.",
                    stacklevel=3,
                )
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = cls._CUBLAS_WORKSPACES[0]
        torch.use_deterministic_algorithms(deterministic)
        torch.backends.cudnn.deterministic = deterministic

    @classmethod
    @torch.compiler.disable
    def _numpy_call(cls, f, args, results) -> tuple:
        """Eager, also inside `torch.compile`, which leaves the call out of
        the compiled graph instead of translating NumPy code into torch."""
        return super()._numpy_call(f, args, results)

    @staticmethod
    def is_traced(value) -> bool:
        return torch.compiler.is_compiling() or (
            isinstance(value, torch.Tensor) and torch._C._functorch.is_functorch_wrapped_tensor(value)
        )

    @staticmethod
    def outside_compilation(f):
        """`f` left out of `torch.compile` (run eagerly; a CUDA graph of a
        training step still records its kernels), as tracing its Python
        would take longer than it saves."""
        return torch.compiler.disable(f)

    @classmethod
    def compile(cls, function, differentiated):
        """`torch.compile` of `function`, unless it is differentiated:
        torch 2.12 cannot differentiate compiled functions twice (derivatives
        on values in training) nor compile the `torch.func` modes. A function
        Inductor cannot compile (e.g. with complex values) runs eagerly, with
        a warning."""
        if differentiated:
            return function
        return _CompiledOrEager(function)

    @classmethod
    def device_of(cls, data: torch.Tensor) -> Device:
        if data.device.type == "cuda":
            return cuda(data.device.index)
        if data.device.type == "cpu":
            return cpu
        raise ValueError(f"TorchBackend does not support the device {data.device}.")

    @classmethod
    def build_tensor(
        cls, data, dtype=Float32, device: Device | str = cpu
    ) -> torch.Tensor:
        converted_type = DTYPES.native(dtype)
        if isinstance(data, torch.Tensor):
            return data.to(dtype=converted_type)
        return torch.tensor(data, dtype=converted_type, device=cls.get_device(device))

    @classmethod
    def cast_dtype(cls, data: torch.Tensor, dtype):
        return data.type(DTYPES.native(dtype))

    @classmethod
    def to_numpy(cls, data: torch.Tensor):
        return data.detach().cpu().numpy()

    @classmethod
    def save_data(cls, data, path: str | Path):
        return torch.save(data, Path(path).with_suffix(".pt"))

    @classmethod
    def load_data(cls, path: str | Path):
        return torch.load(Path(path).with_suffix(".pt"), weights_only=True, map_location="cpu")

    @classmethod
    def memory_consumption(cls, data) -> int:
        return data.element_size() * data.numel()


def _is_compiler_failure(error: Exception) -> bool:
    """Whether `error` says that torch.compile cannot compile a function: its
    backend failed, or the GPU is too old for Triton (raised by Inductor,
    which is imported only once torch.compile has used it)."""
    if isinstance(error, torch._dynamo.exc.BackendCompilerFailed):
        return True
    inductor = sys.modules.get("torch._inductor.exc")
    return inductor is not None and isinstance(error, inductor.GPUTooOldForTriton)


class _CompiledOrEager:
    """A function run through `torch.compile`, eagerly from the first time
    the compiler fails on it (also on a GPU too old for Triton, torch's
    compiler for GPUs).

    torch keeps at most `recompile_limit` compiled variants (shapes, closure
    values) per Python function, and the functions compiled here usually
    share one (e.g. the regions of a plan differ only in their closure); so
    every compiled function adds torch's default budget to the limits."""

    VARIANTS = 8

    def __init__(self, function):
        torch._dynamo.config.recompile_limit += self.VARIANTS
        torch._dynamo.config.accumulated_recompile_limit += self.VARIANTS
        self._eager = function
        # random draws by torch's generators, as eagerly: Inductor's own
        # draws differ from those of the keys
        self._function = torch.compile(function, options={"fallback_random": True})

    def __call__(self, inputs: list) -> list:
        try:
            return self._function(inputs)
        except Exception as error:  # pylint: disable=broad-except
            if not _is_compiler_failure(error):
                raise
            if self._function is self._eager:
                raise
            warnings.warn(
                f"torch.compile cannot compile a region of the graph, it runs eagerly: {error}",
                stacklevel=2,
            )
            self._function = self._eager
            return self._eager(inputs)


register_backend(TorchBackend)
