from __future__ import annotations

import shutil
import subprocess

from dataclasses import dataclass
from functools import cache

from qewton.config.saving.loading import Deserializer
from qewton.config.saving.saving import Serializable, Serializer
from qewton.config.saving.schema_keys import SavingKeys


def cuda_available():
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        subprocess.run(
            ["nvidia-smi"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except Exception:
        return False


@dataclass(frozen=True)
class Device(Serializable):
    """A device data and computations live on. Saved by its kind (and
    index) and loaded as the same canonical object, `cpu` or `cuda(i)`.

    A device is also the placement of a run on one rank (see
    :class:`DataParallel` for several)."""

    #: The number of ranks of the placement.
    world = 1

    @property
    def local_device(self) -> Device:
        """The device of the rank: the device itself."""
        return self

    def __str__(self) -> str:
        """The name of the device, as :func:`device_named` reads it."""
        index = getattr(self, "index", None)
        kind = type(self).__name__.lower()
        return kind if index is None else f"{kind}:{index}"

    def save(self, serializer: Serializer) -> None:
        serializer.set_serialization_data(
            id(self),
            {
                SavingKeys.KEY_TYPE: SavingKeys.KEY_SERIALIZABLE,
                SavingKeys.KEY_CLASS: self.__class__.__name__,
                SavingKeys.KEY_MODULE: self.__class__.__module__,
                "index": getattr(self, "index", None),
            },
        )

    @classmethod
    def construct_new_object(cls, serializer: Deserializer, data_config: dict) -> Device:
        return cpu if cls is CPU else cuda(data_config["index"])

    def ready_to_load(self, serializer: Deserializer, data_config: dict) -> bool:
        return True

    def load(self, serializer: Deserializer, data_config: dict) -> None:
        pass  # the canonical object is complete


@dataclass(frozen=True)
class CPU(Device):
    pass


@dataclass(frozen=True)
class CUDA(Device):
    index: int


@cache
def cuda(index: int) -> CUDA:
    return CUDA(index)


cpu = CPU()


def device_named(name: str) -> Device:
    """The device named `name`: ``"cpu"``, ``"cuda"`` (the first GPU) or
    ``"cuda:i"``."""
    kind, _, index = name.partition(":")
    if kind == "cpu" and not index:
        return cpu
    if kind == "cuda":
        return cuda(int(index or 0))
    raise ValueError(f"No device is named {name!r}; devices are 'cpu', 'cuda' and 'cuda:i'.")


def saved_placement(placement: Device | DataParallel) -> str | list[str]:
    """`placement` as it is written to a file: the name of a device, or the
    names of several with one rank each (:func:`loaded_placement`)."""
    if isinstance(placement, DataParallel):
        return [str(device) for device in placement.devices]
    return str(placement)


def loaded_placement(saved: str | list[str]) -> Device | DataParallel:
    """The placement written as `saved` (:func:`saved_placement`)."""
    if isinstance(saved, list):
        return DataParallel(map(device_named, saved))
    return device_named(saved)


class DataParallel:
    """A placement of a run over several devices, one rank (a process) per
    device: the sample dims of its sources (`DataNode.sample_axes`) are
    divided across the ranks, every rank holds all parameters, and
    reductions over the divided dims combine across the ranks.

    A placement belongs to the environment of a run and is saved only when
    asked (:func:`~qewton.config.saving.callables.save`).

    Args:
        devices: The devices, all CPUs or all GPUs; one rank runs on each.
    """

    def __init__(self, devices) -> None:
        self.devices: tuple[Device, ...] = tuple(devices)
        if len(self.devices) < 1:
            raise ValueError("A placement needs at least one device.")
        if len({type(device) for device in self.devices}) > 1:
            raise ValueError(f"The devices of a placement are of one kind, not {self.devices}.")

    @property
    def world(self) -> int:
        """The number of ranks."""
        return len(self.devices)

    @property
    def local_device(self) -> Device:
        """The device of a rank in its own process: the CPU, or its GPU, the
        only one a rank sees (`cuda(0)`)."""
        return cpu if self.devices[0] == cpu else cuda(0)

    def __eq__(self, other) -> bool:
        return isinstance(other, DataParallel) and other.devices == self.devices

    def __hash__(self) -> int:
        return hash(self.devices)

    def __repr__(self) -> str:
        return f"DataParallel({list(self.devices)})"
