"""JAX's devices for Qewton's devices."""

import contextlib

import jax

from qewton.config.devices import CPU, CUDA, Device, cpu, cuda


def get_jax_device(device: Device | str) -> jax.Device:
    """The JAX device of a Qewton device (or of "cpu", "cuda", "cuda:i"):
    `cuda(i)` is the i-th GPU of this process, also when JAX runs
    distributed over several processes."""
    if isinstance(device, str):
        device = cpu if device == "cpu" else cuda(int(device.split(":")[1]) if ":" in device else 0)
    if isinstance(device, CPU):
        return jax.local_devices(backend="cpu")[0]
    if isinstance(device, CUDA):
        return jax.local_devices(backend="gpu")[device.index]
    raise ValueError(f"JaxBackend does not support the device {device}.")


def computing_on(device: Device | str):
    """The context in which JAX computes on `device`: new arrays are placed
    there, drawn ones too (they follow the key). Given only ``device=``, JAX
    computes some factories (e.g. `arange`) on its default device, a GPU,
    and copies the result."""
    return jax.default_device(get_jax_device(device))


def on_device_of(values: tuple | list):
    """The context a computation on `values` runs in: on the device of the
    first array among them that has one (not a traced value). Eagerly, JAX
    makes new arrays (constants, the seed of a gradient) on its default
    device, a GPU, and copies them to and fro for a computation on the
    CPU."""
    for value in values:
        if isinstance(value, jax.Array) and not isinstance(value, jax.core.Tracer):
            return jax.default_device(next(iter(value.devices())))
    return contextlib.nullcontext()


def qewton_device(device: jax.Device) -> Device:
    """The Qewton device of a JAX device of this process."""
    if device.platform == "cpu":
        return cpu
    if device.platform == "gpu":
        return cuda(jax.local_devices(backend="gpu").index(device))
    raise ValueError(f"JaxBackend does not support the device {device}.")
