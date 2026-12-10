"""TensorFlow's devices for Qewton's devices."""

import contextlib

import tensorflow as tf

from qewton.config.devices import CPU, CUDA, Device, cpu, cuda


def get_tf_device(device: Device | str) -> str:
    """The TensorFlow device name of a Qewton device (or of "cpu", "cuda",
    "cuda:i")."""
    if isinstance(device, str):
        device = cpu if device == "cpu" else cuda(int(device.split(":")[1]) if ":" in device else 0)
    if isinstance(device, CPU):
        return "/CPU:0"
    if isinstance(device, CUDA):
        return f"/GPU:{device.index}"
    raise ValueError(f"TensorflowBackend does not support the device {device}.")


def on_device_of(values: tuple | list) -> contextlib.AbstractContextManager:
    """`tf.device` of the first tensor among `values` that has a device:
    without, TensorFlow places operations on its first GPU, also for values
    on the CPU (which XLA then cannot read)."""
    for value in values:
        if isinstance(value, tf.Tensor) and value.device:
            return tf.device(value.device)
    return contextlib.nullcontext()


def qewton_device(name: str) -> Device:
    """The Qewton device of a TensorFlow device name; a name without a device
    (a value inside `tf.function`) gives the device TensorFlow places
    computations on by default."""
    if "device:" not in name:
        return cuda(0) if tf.config.list_logical_devices("GPU") else cpu
    kind, index = name.rsplit("device:", 1)[1].split(":")
    if kind == "CPU":
        return cpu
    if kind == "GPU":
        return cuda(int(index))
    raise ValueError(f"TensorflowBackend does not support the device {name}.")
