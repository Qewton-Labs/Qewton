"""JAX's devices for Qewton's devices."""

import jax

from qewton.config.devices import CPU, CUDA, Device, cpu, cuda


def get_jax_device(device: Device | str) -> jax.Device:
    """The JAX device of a Qewton device (or of "cpu", "cuda", "cuda:i")."""
    if isinstance(device, str):
        device = cpu if device == "cpu" else cuda(int(device.split(":")[1]) if ":" in device else 0)
    if isinstance(device, CPU):
        return jax.devices("cpu")[0]
    if isinstance(device, CUDA):
        return jax.devices("gpu")[device.index]
    raise ValueError(f"JaxBackend does not support the device {device}.")


def computing_on(device: Device | str):
    """The context in which JAX computes on `device`: new arrays are placed
    there, drawn ones too (they follow the key). Given only ``device=``, JAX
    computes some factories (e.g. `arange`) on its default device, a GPU,
    and copies the result."""
    return jax.default_device(get_jax_device(device))


def qewton_device(device: jax.Device) -> Device:
    """The Qewton device of a JAX device."""
    if device.platform == "cpu":
        return cpu
    if device.platform == "gpu":
        return cuda(jax.devices("gpu").index(device))
    raise ValueError(f"JaxBackend does not support the device {device}.")
