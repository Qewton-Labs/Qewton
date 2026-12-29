from __future__ import annotations
import contextlib
import inspect
from pathlib import Path
from collections.abc import Callable
from typing import Generic, TypeVar, ClassVar, TYPE_CHECKING, Protocol, Any

import numpy as np

from qewton.backends.dtype_table import DTypeTable
from qewton.backends.unsupported import Unsupported
from qewton.config import dtypes as qt_dtypes
from qewton.config.devices import Device, cpu
from qewton.config.saving.loading import Deserializer
from qewton.config.saving.saving import Serializable, Serializer
from qewton.config.saving.schema_keys import SavingKeys

if TYPE_CHECKING:
    from qewton.backends.param import ParameterBackend
    from qewton.backends.grad import GradBackend
    from qewton.backends.math import MathBackend
    from qewton.backends.optim import OptimBackend
    from qewton.backends.nn import NNBackend
    from qewton.backends.linalg import LinAlgBackend
    from qewton.backends.random import RandomBackend
    from qewton.backends.transfer import TransferBackend
    from qewton.backends.profile import ProfileBackend
    from qewton.backends.parallel import ParallelBackend
    from qewton.backends.precision import Float32Precision


class ArrayLike(Protocol):

    def reshape(self, *new_shape) -> "TensorType": ...  # type: ignore

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def size(self) -> int: ...

    def __len__(self) -> int: ...

    def __getitem__(self, key) -> Any: ...

    def __setitem__(self, key, value): ...

    def __sub__(self, other) -> "TensorType": ...  # type: ignore

    def __add__(self, other) -> "TensorType": ...  # type: ignore

    def __mul__(self, other) -> "TensorType": ...  # type: ignore

    def __rmul__(self, other) -> "TensorType": ...  # type: ignore

    def __truediv__(self, other) -> "TensorType": ...  # type: ignore

    def __pow__(self, other) -> "TensorType": ...  # type: ignore


TensorType = TypeVar("TensorType", bound=ArrayLike)

#: The context of a computation that needs none (reentrant, so shared).
_NOWHERE = contextlib.nullcontext()


class Backend(Serializable, Generic[TensorType]):
    """A Container that allows the connection of Qewton to any other library,
    which then might perform computations.
    Pre-defined subclasses require the implementation of certain methods.

    All backends are expected to be stateless, and only contain class methods.

    A protocol (e.g. `MathBackend`, declared with `protocol=True`) declares
    its ops as abstract static methods. A part of a backend implementing a
    protocol (e.g. `TorchMathBackend`) implements every op or declares it
    `Unsupported`; otherwise defining the class raises `TypeError`.
    """

    default_dtype: ClassVar[type[TensorType]]  # type: ignore
    #: Whether it computes in the memory of the host only (NumPy): its nodes
    #: stay on the CPU wherever the graph around them is placed.
    on_host: ClassVar[bool] = False

    def __init_subclass__(cls, protocol: bool = False, **kwargs):
        super().__init_subclass__(**kwargs)
        if protocol:
            return
        missing = sorted(
            name
            for name in dir(cls)
            if getattr(inspect.getattr_static(cls, name), "__isabstractmethod__", False)
        )
        if missing:
            raise TypeError(
                f"{cls.__name__} must implement or declare Unsupported: {', '.join(missing)}."
            )

    @classmethod
    def placed(cls, values: tuple | list) -> contextlib.AbstractContextManager:
        """The context a computation on `values` runs in so that it runs on
        their device, as a node call does (`Node.__call__`), with what it
        makes (constants, draws) there too. Nothing in libraries that make
        new tensors where they are told (NumPy, torch); TensorFlow and JAX
        place them on their first GPU unless told otherwise.""" 
        return _NOWHERE

    @classmethod
    def on(cls, device: Device | str) -> contextlib.AbstractContextManager:
        """The context computations run in so that they run on `device`, as a
        geometry's do when it samples onto `device` and a node without
        inputs does on its own device. Nothing in libraries that make new
        tensors where they are told (see :meth:`placed`)."""
        return _NOWHERE

    @classmethod
    def unsupported_ops(cls) -> frozenset[str]:
        """The ops of the protocol this backend part declares `Unsupported`."""
        return frozenset(
            name for name in dir(cls) if isinstance(inspect.getattr_static(cls, name), Unsupported)
        )

    @classmethod
    def save(cls, serializer: Serializer) -> None:
        node_config = {
            SavingKeys.KEY_TYPE: SavingKeys.KEY_SERIALIZABLE,
            SavingKeys.KEY_CLASS: cls.__name__,
            SavingKeys.KEY_MODULE: cls.__module__,
        }
        serializer.set_serialization_data(id(cls), node_config)

    @classmethod
    def construct_new_object(cls, serializer: Deserializer, data_config: dict) -> Any:
        return cls  # Return the class itself, as backends are stateless and don't require instantiation


class ComputingBackend(Backend[TensorType]):
    #: Whether functions it compiles can call the host (`numpy_call`) from
    #: inside, so that they need not end there.
    compiles_host_calls: ClassVar[bool] = False

    math: ClassVar[type[MathBackend]]
    random: ClassVar[type[RandomBackend]]
    linalg: ClassVar[type[LinAlgBackend]]
    transfer: ClassVar[type[TransferBackend]]
    profile: ClassVar[type[ProfileBackend]]
    parallel: ClassVar[type[ParallelBackend]]

    dtypes: ClassVar[DTypeTable]

    @classmethod
    def parts(cls) -> dict[str, type[Backend]]:
        """The parts of this backend by name, each implementing a protocol."""
        return {
            "math": cls.math,
            "random": cls.random,
            "linalg": cls.linalg,
            "transfer": cls.transfer,
            "profile": cls.profile,
            "parallel": cls.parallel,
        }

    @staticmethod
    def constant(x: TensorType) -> TensorType:
        """`x` as a value derivatives do not follow, holding no record of
        the derivatives it was computed with; this backend computes none,
        so `x` itself."""
        return x

    @staticmethod
    def is_traced(value: Any) -> bool:
        """Whether `value` is a placeholder of a function being traced or
        transformed (e.g. a JAX tracer, a symbolic TF tensor, a torch value
        inside `torch.compile` or `torch.func`) rather than a computed
        value: it is not kept beyond the call, e.g. in a node."""
        return False

    @staticmethod
    def outside_compilation(f: Callable) -> Callable:
        """`f` run as it is, also inside a function this backend compiles:
        for a call whose Python is costly to trace (e.g. a graph run inside
        a node) where the compiler traces Python (torch); `f` itself where
        it traces values only (JAX, TF)."""
        return f

    @classmethod
    def vmap(cls, f: Callable, in_axes: tuple, out_axes: int = 0) -> Callable:
        """`f` of single members run over many (`math.vmap`), each member
        drawing random numbers of its own: where keys are values of the
        backend (JAX, TF, portable mode), each member draws from its own
        key, split from the current one; else the backend draws different
        numbers per member itself (torch, the loop of NumPy)."""
        random = cls.random
        if random.host_keys and random.portable is None:
            return cls.math.vmap(f, in_axes, out_axes)

        def batched(*args):
            members = {cls.math.shape(a)[axis] for a, axis in zip(args, in_axes) if axis is not None}
            if len(members) != 1:
                raise ValueError(f"The mapped arguments need one number of members, got {sorted(members)}.")
            keys = cls.math.stack(list(random.split(random.key(), members.pop())))

            def single(key, *values):
                with random.keyed(key):
                    return f(*values)

            return cls.math.vmap(single, (0, *in_axes), out_axes)(keys, *args)

        return batched

    @classmethod
    def unsupported_ops(cls) -> frozenset[str]:
        """The ops its parts declare `Unsupported`, as `"part.op"`."""
        return frozenset(
            f"{name}.{op}" for name, part in cls.parts().items() for op in part.unsupported_ops()
        )

    @classmethod
    def build_tensor(
        cls, data, dtype: Any = qt_dtypes.Float32, device: Device | str = cpu
    ) -> TensorType:
        """Builds a tensor from the given data.

        Args:
            data: The data to build the tensor from.

        Returns:
            TensorType: The built tensor.
        """
        raise NotImplementedError(
            "The build_tensor method must be implemented by subclasses of Backend."
        )

    @classmethod
    def to(cls, data, device):
        """Moves the data to the given device.

        Args:
            data (TensorType): The data to move.
            device (str): The device to move the data to.

        Returns:
            TensorType: The moved data.
        """
        raise NotImplementedError(
            "The moving to a different device is backend dependent."
        )

    @classmethod
    def exchanged(cls, data) -> Any:
        """`data` as an object another library takes with DLPack
        (`from_dlpack`), with all computations writing it done.

        Args:
            data (TensorType): The data to hand over.

        Returns:
            An object with `__dlpack__` and `__dlpack_device__`.
        """
        raise NotImplementedError("The exchange of data is backend dependent.")

    @classmethod
    def from_exchanged(cls, exchanged: Any) -> TensorType:
        """A tensor of this backend for the data of `exchanged` (see
        :meth:`exchanged`), on its device and sharing its memory, without a
        copy: a change of one in place is a change of the other.

        Args:
            exchanged: An object of another library with `__dlpack__`.

        Returns:
            TensorType: The tensor.
        """
        raise NotImplementedError("The exchange of data is backend dependent.")

    @classmethod
    def copy(cls, data) -> TensorType:
        """A copy of `data` in memory of its own, on its device.

        Args:
            data (TensorType): The data to copy.

        Returns:
            TensorType: The copy.
        """
        raise NotImplementedError("Copying is backend dependent.")

    @classmethod
    def apply_float32_precision(cls, precision: "Float32Precision") -> None:
        """Sets the library to compute float32 matrix products and
        convolutions in `precision` (process-wide); called through
        :func:`~qewton.backends.set_float32_precision`."""
        raise NotImplementedError("The float32 precision is backend dependent.")

    @classmethod
    def apply_cpu_threads(cls, threads: int) -> None:
        """Sets the library to compute on the CPU with `threads` threads
        (process-wide); called through
        :func:`~qewton.backends.set_cpu_threads`."""
        raise NotImplementedError("The CPU threads are backend dependent.")

    @classmethod
    def apply_determinism(cls, deterministic: bool) -> None:
        """Sets the library to compute deterministically or not
        (process-wide); called through
        :func:`~qewton.backends.set_deterministic`."""
        raise NotImplementedError("Deterministic computing is backend dependent.")

    @classmethod
    def compile(
        cls, function: Callable[[list], list], differentiated: bool
    ) -> Callable[[list], list]:
        """`function` (from a list of tensors to a list of tensors, without
        effects) as the backend runs it best: compiled where the backend
        compiles it, else unchanged. Called once per function; the result
        may be called with inputs of other shapes.

        Args:
            function: The function, e.g. a region of a plan.
            differentiated: Whether its outputs are differentiated with
                respect to its inputs inside the run, so that training
                differentiates these derivatives again.
        """
        raise NotImplementedError("Compiling is backend dependent.")

    @classmethod
    def numpy_call(cls, f: Callable, args: tuple | list, results: tuple | list) -> tuple:
        """`f` called on NumPy arrays of `args`, also inside compiled and
        differentiated code; its outputs as values on the device of the
        first argument.

        Args:
            f: Takes NumPy arrays, returns a tuple of arrays (e.g. NumPy,
                SciPy, FEM packages).
            args: The values passed as arrays.
            results: `(shape, dtype)` of every output, a Qewton dtype;
                outputs are converted to it. A shape, or a size in it, may
                be None (not known) outside compiled code.

        Raises:
            ValueError: If an output of `f` has another shape; if a size is
                not known and the backend needs it to compile (JAX).

        Not differentiable: differentiating through it raises; give `f`
        a rule with `grad.custom_vjp`. The plan of a graph calls nodes of the
        NumPy backend so, with their rules (:mod:`qewton.graphs.host_steps`).

        On a GPU, the copies to the host and back run in a profiler scope
        (`Component.TRANSFER`), except inside a function compiled by JAX or
        TensorFlow, whose runtime makes them.
        """
        return cls._numpy_call(f, args, results)

    @classmethod
    def _numpy_call(cls, f: Callable, args: tuple | list, results: tuple | list) -> tuple:
        """`numpy_call` on concrete values, for backends running eagerly."""
        device = cls.device_of(args[0]) if args else cpu
        with cls._copying(device):
            arrays = [cls.to_numpy(arg) for arg in args]
        outputs = checked_outputs(f(*arrays), results)
        with cls._copying(device):
            return tuple(cls.build_tensor(output, dtype, device) for output, (_, dtype) in zip(outputs, results))

    @classmethod
    def _copying(cls, device: Device) -> contextlib.AbstractContextManager:
        """The profiler scope of copies between `device` and the host; none
        on the CPU, where nothing is copied to another device."""
        from qewton.backends.profile import Component, Scope

        return contextlib.nullcontext() if device == cpu else cls.profile.scope(Scope(Component.TRANSFER))

    @classmethod
    def dtype_of(cls, data) -> Any:
        """The Qewton dtype (e.g. `Float32`) of `data`.

        Raises:
            ValueError: If the dtype of `data` has no Qewton dtype.
        """
        return cls.dtypes.qewton(data.dtype)

    @classmethod
    def device_of(cls, data) -> Device:
        """The device `data` lives on.

        Args:
            data (TensorType): A tensor of this backend.

        Returns:
            Device: `cpu` or `cuda(i)`.
        """
        raise NotImplementedError("The device of data is backend dependent.")

    @classmethod
    def move_to_same_device(cls, data, reference) -> TensorType:
        """Moves the data to the same device as the reference.

        Args:
            data (TensorType): The data to move.
            reference (TensorType): The reference data.
        Returns:
            TensorType: The moved data.
        """
        raise NotImplementedError("The moving to the same device is backend dependent.")

    @classmethod
    def cast_dtype(cls, data, dtype):
        """Changes the data type of the given data.

        Args:
            data (TensorType): The data to change the type of.
            dtype (qt_dtypes): The new type of the data.

        Returns:
            TensorType: The data with the new type.
        """
        raise NotImplementedError("The type changing is backend dependent")

    @classmethod
    def to_numpy(cls, data):
        """Converts this backend's tensor type to a plain numpy array.

        Args:
            data (TensorType): The data to convert.

        Returns:
            np.ndarray: The converted data.
        """
        raise NotImplementedError("The conversion to numpy is backend dependent.")

    @classmethod
    def save_data(cls, data, path: str | Path):
        """Saves the given data to the given path.

        Args:
            data (TensorType): The data to save.
            path (str | Path): The path to save the data to.
        """
        raise NotImplementedError(
            "The saving method must be implemented by subclasses of Backend."
        )

    @classmethod
    def load_data(cls, path: str | Path) -> TensorType:
        """Loads the data from the given path.

        Args:
            path (str | Path): The path to load the data from.
        Returns:
            TensorType: The loaded data.
        """
        raise NotImplementedError(
            "The loading method must be implemented by subclasses of Backend."
        )

    @classmethod
    def memory_consumption(cls, data) -> int:
        """Returns the memory consumption of the given data in bytes.

        Args:
            data (TensorType): The data to calculate the memory consumption of.
        """
        raise NotImplementedError(
            "The memory consumption method must be implemented by subclasses of Backend."
        )


class DeepLearningBackend(ComputingBackend[TensorType]):
    """A Backend that implements all the necessary methods for deep learning.

    Note that this structure is similar to Keras' backends.
    """

    grad: ClassVar[type[GradBackend]]
    optim: ClassVar[type[OptimBackend]]
    nn: ClassVar[type[NNBackend]]
    param: ClassVar[type[ParameterBackend]]

    @classmethod
    def parts(cls) -> dict[str, type[Backend]]:
        return super().parts() | {"nn": cls.nn, "grad": cls.grad, "param": cls.param, "optim": cls.optim}

    @classmethod
    def constant(cls, x: TensorType) -> TensorType:
        return cls.grad.constant(x)

    @classmethod
    def numpy_call(cls, f: Callable, args: tuple | list, results: tuple | list) -> tuple:
        call = lambda *values: cls._numpy_call(f, values, results)  # noqa: E731
        return cls.grad.custom_vjp(call, _not_differentiable)(*args)

    @classmethod
    def from_numpy(cls, data, dtype=qt_dtypes.Float32):
        """Converts a numpy array to the standard datatype of this backend.

        Args:
            data (np.ndarray): The numpy array to convert.

        Returns:
            TensorType: The converted data.
        """
        raise NotImplementedError(
            "The from_numpy method must be implemented by subclasses of Backend."
        )

    @classmethod
    def get_device(cls, device: Device):
        raise NotImplementedError(
            "The get_device method must be implemented by subclasses of Backend."
        )

    @classmethod
    def available_devices(cls) -> list[Device]:
        """The devices this backend can compute on, the CPU first, e.g. to
        choose a GPU if there is one::

            device = qewton.cuda(0) if qewton.cuda(0) in backend.available_devices() else qewton.cpu
        """
        raise NotImplementedError("The available devices are backend dependent.")


def save_array(array: np.ndarray, path: str | Path) -> None:
    """Saves `array` as `.npz` with the name of its dtype; dtypes NumPy
    does not know (bfloat16) are stored as their bits."""
    bits = array if array.dtype.isbuiltin else array.view(f"u{array.dtype.itemsize}")
    np.savez(Path(path).with_suffix(".npz"), data=bits, dtype=str(array.dtype))


def load_array(path: str | Path, numpy_dtype: Callable[[str], Any]) -> np.ndarray:
    """The array saved by `save_array`, in the dtype `numpy_dtype` gives
    for the saved name."""
    with np.load(Path(path).with_suffix(".npz")) as stored:
        dtype = numpy_dtype(str(stored["dtype"]))
        array = stored["data"]
    return array if array.dtype == dtype else array.view(dtype)


def checked_outputs(outputs: Any, results: tuple | list) -> tuple:
    """The outputs of a function of `numpy_call` as a tuple, checked
    against `results`."""
    outputs = tuple(np.asarray(output) for output in outputs)
    if len(outputs) != len(results):
        raise ValueError(f"The function returned {len(outputs)} outputs, `results` declares {len(results)}.")
    for i, (output, (shape, _)) in enumerate(zip(outputs, results)):
        if not _agrees(output.shape, shape):
            raise ValueError(f"Output {i} of the function has shape {output.shape}, `results` declares {tuple(shape)}.")
    return outputs


def _agrees(shape: tuple, declared: tuple | None) -> bool:
    """Whether `shape` is the declared one, None standing for any size."""
    return declared is None or len(shape) == len(declared) and all(
        size is None or n == size for n, size in zip(shape, declared)
    )


def _not_differentiable(inputs, outputs, cotangents):
    raise ValueError(
        "A function called with `numpy_call` has no derivative; give it a rule with "
        "`grad.custom_vjp`."
    )
