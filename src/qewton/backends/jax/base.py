import os
import warnings
from pathlib import Path

# JAX reserves most of a GPU's memory at its first use unless told not to;
# Qewton shares the GPU with other backends and processes. A setting of the
# user is kept.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

# Float64 (the dtypes of the library include it) needs x64 in JAX.
jax.config.update("jax_enable_x64", True)

from jax._src.core import trace_state_clean  # noqa: E402  no public API tells whether JAX traces
from qewton.backends.base import DeepLearningBackend, checked_outputs, load_array, save_array  # noqa: E402
from qewton.backends.jax.device import computing_on, get_jax_device, on_device_of, qewton_device  # noqa: E402
from qewton.backends.jax.dtypes import DTYPES  # noqa: E402
from qewton.backends.jax.grad import JaxGradBackend  # noqa: E402
from qewton.backends.jax.linalg import JaxLinAlgBackend  # noqa: E402
from qewton.backends.jax.math import JaxMathBackend  # noqa: E402
from qewton.backends.jax.nn import JaxNNBackend  # noqa: E402
from qewton.backends.jax.optim import JaxOptimBackend  # noqa: E402
from qewton.backends.jax.param import JaxParameterBackend  # noqa: E402
from qewton.backends.jax.random import JaxRandomBackend  # noqa: E402
from qewton.backends.jax.transfer import JaxTransferBackend  # noqa: E402
from qewton.backends.jax.profile import JaxProfileBackend, JaxProgram  # noqa: E402
from qewton.backends.jax.parallel import JaxParallelBackend  # noqa: E402
from qewton.backends.precision import Float32Precision  # noqa: E402
from qewton.backends.selection import register_backend  # noqa: E402
from qewton.config.devices import Device, cpu  # noqa: E402
from qewton.config.dtypes import Float32  # noqa: E402


class JaxBackend(DeepLearningBackend[jax.Array]):
    """The backend computing with JAX.

    Arrays are placed explicitly on their device (`jax.device_put`); float64
    is enabled (`jax_enable_x64`), and JAX does not reserve GPU memory in
    advance unless `XLA_PYTHON_CLIENT_PREALLOCATE` is set. Compiled regions
    run through `jax.jit`.
    """

    math = JaxMathBackend
    nn = JaxNNBackend
    grad = JaxGradBackend
    optim = JaxOptimBackend
    linalg = JaxLinAlgBackend
    param = JaxParameterBackend
    random = JaxRandomBackend
    transfer = JaxTransferBackend
    profile = JaxProfileBackend
    parallel = JaxParallelBackend

    default_dtype = jax.Array
    compiles_host_calls = True

    dtypes = DTYPES

    @classmethod
    def get_device(cls, device: Device | str) -> jax.Device:
        return get_jax_device(device)

    @classmethod
    def available_devices(cls) -> list[Device]:
        try:
            gpus = jax.local_devices(backend="gpu")
        except RuntimeError:  # no GPU backend
            gpus = []
        return [cpu, *(qewton_device(gpu) for gpu in gpus)]

    @classmethod
    def device_of(cls, data: jax.Array) -> Device:
        """The device of `data`; of a traced value, that of the value it
        traces. Inside `jax.jit` a value has no device yet: the default
        device, while arrays created there are placed with the computation."""
        while isinstance(data, jax.core.Tracer):
            # JVP tracers keep their primal, batching tracers their value
            data = getattr(data, "primal", getattr(data, "val", None))
        if not isinstance(data, jax.Array):  # e.g. a jaxpr variable under `jit`
            return qewton_device(jax.local_devices()[0])
        (device,) = data.devices()
        return qewton_device(device)

    @classmethod
    def placed(cls, values: tuple | list):
        return on_device_of(values)

    @classmethod
    def on(cls, device: Device | str):
        return computing_on(device)

    @classmethod
    def to(cls, data: jax.Array, device) -> jax.Array:
        return jax.device_put(data, get_jax_device(device))

    @classmethod
    def exchanged(cls, data: jax.Array) -> jax.Array:
        return data.block_until_ready()

    @classmethod
    def from_exchanged(cls, exchanged) -> jax.Array:
        return jax.dlpack.from_dlpack(exchanged)

    @classmethod
    def copy(cls, data: jax.Array) -> jax.Array:
        return jnp.array(data, copy=True)

    @classmethod
    def move_to_same_device(cls, data, reference) -> jax.Array:
        if isinstance(reference, jax.Array):
            return jax.device_put(data, get_jax_device(cls.device_of(reference)))
        return data

    @classmethod
    def from_numpy(cls, data, dtype=Float32) -> jax.Array:
        return jax.device_put(np.asarray(data, DTYPES.native(dtype)), get_jax_device(cpu))

    @classmethod
    def build_tensor(cls, data, dtype=Float32, device: Device | str = cpu) -> jax.Array:
        native = DTYPES.native(dtype)
        if isinstance(data, jax.Array):
            return data.astype(native)
        # a copy: on the CPU, JAX may share the memory of a NumPy array
        array = np.array(data, native)
        if array.ndim == 0 and get_jax_device(device) == get_jax_device(cpu):
            # a scalar on the CPU is not bound to it: as torch's CPU scalars,
            # it computes with arrays on any device
            with jax.default_device(get_jax_device(cpu)):
                return jax.numpy.asarray(array)
        return jax.device_put(array, get_jax_device(device))

    @classmethod
    def cast_dtype(cls, data: jax.Array, dtype) -> jax.Array:
        return data.astype(DTYPES.native(dtype))

    @classmethod
    def to_numpy(cls, data: jax.Array) -> np.ndarray:
        return np.asarray(data)

    @classmethod
    def save_data(cls, data, path: str | Path):
        save_array(np.asarray(data), path)

    @classmethod
    def load_data(cls, path: str | Path) -> jax.Array:
        return jax.device_put(load_array(path, jax.numpy.dtype), get_jax_device(cpu))

    @classmethod
    def memory_consumption(cls, data) -> int:
        return data.nbytes

    @staticmethod
    def is_traced(value) -> bool:
        return isinstance(value, jax.core.Tracer)

    @classmethod
    def compile(cls, function, differentiated):
        """`jax.jit` of `function`; JAX differentiates jitted functions to
        any order. Inputs that are no arrays (e.g. strings, numbers of
        Python) are static: the function is traced again for other values."""
        return _Jitted(function)

    @classmethod
    def _numpy_call(cls, f, args, results) -> tuple:
        """`jax.pure_callback` in jitted and differentiated code
        (sequentially under `vmap`)."""
        if trace_state_clean() and not any(cls.is_traced(arg) for arg in args):
            return super()._numpy_call(f, args, results)
        if any(shape is None or None in shape for shape, _ in results):
            raise ValueError(
                "JAX compiles a call of a NumPy function only with the shapes of its outputs, but a size is not "
                "known. Declare it in the data configuration of the output, or run without compilation."
            )
        shapes = tuple(jax.ShapeDtypeStruct(tuple(shape), DTYPES.native(dtype)) for shape, dtype in results)

        def on_host(*arrays):
            outputs = checked_outputs(f(*[np.asarray(a) for a in arrays]), results)
            return tuple(output.astype(spec.dtype) for output, spec in zip(outputs, shapes))

        return tuple(jax.pure_callback(on_host, shapes, *args, vmap_method="sequential"))

    @classmethod
    def apply_float32_precision(cls, precision: Float32Precision) -> None:
        jax.config.update(
            "jax_default_matmul_precision",
            "highest" if precision is Float32Precision.FULL else "tensorfloat32",
        )

    @classmethod
    def apply_cpu_threads(cls, threads: int) -> None:
        """XLA offers no setting of its CPU threads (one per core); the
        cores of the process limit them (e.g. `taskset`)."""
        warnings.warn(
            "JAX has no setting of its CPU threads; it keeps one thread per core available to "
            "the process. Limit the process's cores instead, e.g. with taskset.",
            stacklevel=3,
        )

    _DETERMINISTIC_FLAG = "--xla_gpu_deterministic_ops"

    @classmethod
    def apply_determinism(cls, deterministic: bool) -> None:
        """XLA's deterministic GPU operations, a flag in `XLA_FLAGS` read
        when JAX starts its backends (on the CPU, XLA is deterministic)."""
        from jax._src import xla_bridge

        flags = os.environ.get("XLA_FLAGS", "").split()
        kept = [flag for flag in flags if not flag.startswith(cls._DETERMINISTIC_FLAG)]
        wanted = kept + [f"{cls._DETERMINISTIC_FLAG}=true"] if deterministic else kept
        if wanted == flags:
            return
        os.environ["XLA_FLAGS"] = " ".join(wanted)
        if xla_bridge.backends_are_initialized() and any(
            device.platform != "cpu" for device in jax.devices()
        ):
            warnings.warn(
                "Deterministic computing was switched after JAX started its GPU backend; it "
                "takes effect in the next process. Call set_deterministic before the first "
                "computation.",
                stacklevel=3,
            )



class _Jitted:
    """A function of a list of inputs, run through `jax.jit` with the
    inputs that are no arrays as static arguments (they must be hashable)."""

    def __init__(self, function):
        self._function = function
        self._jitted = JaxProgram(self._run, "region", static_argnums=1)

    def _run(self, arrays: list, statics: tuple) -> list:
        inputs: list = list(arrays)
        for index, value in statics:
            inputs.insert(index, value)
        return self._function(inputs)

    def __call__(self, inputs: list) -> list:
        arrays = [value for value in inputs if isinstance(value, (jax.Array, np.ndarray))]
        statics = tuple(
            (index, value)
            for index, value in enumerate(inputs)
            if not isinstance(value, (jax.Array, np.ndarray))
        )
        return self._jitted(arrays, statics)


register_backend(JaxBackend)
