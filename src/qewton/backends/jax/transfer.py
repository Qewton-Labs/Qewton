import jax

from qewton.backends.jax.device import get_jax_device
from qewton.backends.transfer import CompletedTransfer, Transfer, TransferBackend
from qewton.config.devices import Device


class JaxTransferBackend(TransferBackend[jax.Array]):
    """`jax.device_put` returns at once and copies while the caller goes on;
    later operations on the values wait for the copy."""

    @staticmethod
    def start(values: list[jax.Array], device: Device | str) -> Transfer[jax.Array]:
        target = get_jax_device(device)
        return CompletedTransfer([jax.device_put(value, target) for value in values])
