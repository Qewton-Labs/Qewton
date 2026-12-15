import contextlib
from collections.abc import Callable
from typing import Any

import torch

from qewton.backends.grad import DifferentiationMode, GradBackend


class TorchGradBackend(GradBackend[torch.Tensor]):
    """Differentiation in PyTorch.

    Reverse mode uses autograd on the values at hand, so nothing is computed
    again; forward mode, reverse mode on functions without values at hand
    and every derivative inside a transform of `torch.func` (e.g. `vmap`, a
    compiled training step, where autograd does not reach or
    `torch.compile` cannot differentiate twice) use `torch.func`, which
    evaluates the function again.
    """

    @staticmethod
    @contextlib.contextmanager
    def functional():
        """Inside it, the code runs in a transform of `torch.func` that
        `torch.compile` traces (a compiled training step): derivatives use
        `torch.func`. Outside `torch.compile`, torch tells it itself."""
        global _functional
        before, _functional = _functional, True
        try:
            yield
        finally:
            _functional = before

    @staticmethod
    def vjp(f: Callable, x: torch.Tensor, u: Any = None, has_aux: bool = False) -> tuple:
        if u is not None and not _transformed():
            return (u, lambda cotangent: _autograd(u, x, cotangent), *((None,) if has_aux else ()))
        u, pullback, *aux = torch.func.vjp(f, x, has_aux=has_aux)
        return (u, lambda cotangent: pullback(cotangent)[0], *aux)

    @staticmethod
    def jvp(f: Callable, x: torch.Tensor, tangent: torch.Tensor, has_aux: bool = False) -> tuple:
        return torch.func.jvp(f, (x,), (tangent,), has_aux=has_aux)

    @staticmethod
    def custom_vjp(f: Callable, vjp: Callable) -> Callable:
        return lambda *inputs: _WithRule.apply(f, vjp, *inputs)

    @staticmethod
    def track(x: torch.Tensor) -> torch.Tensor:
        """`x` itself if autograd follows it already, else a new leaf
        sharing its memory (`x` stays unchanged)."""
        if not x.requires_grad and not _transformed():
            return x.detach().requires_grad_(True)
        return x

    @staticmethod
    def constant(x: torch.Tensor) -> torch.Tensor:
        return x.detach()

    @staticmethod
    def replays(mode: DifferentiationMode) -> bool:
        return mode in (DifferentiationMode.FORWARD, DifferentiationMode.FORWARD_OVER_REVERSE)

    @staticmethod
    def auto_mode(order: int, x_size: int | None, u_size: int | None) -> DifferentiationMode:
        # Reverse mode on the values computes nothing again; in eager torch
        # it is faster than forward mode, which evaluates the path again.
        return DifferentiationMode.REVERSE if order == 1 else DifferentiationMode.REVERSE_OVER_REVERSE


#: Set by `TorchGradBackend.functional`.
_functional = False


def _transformed() -> bool:
    """Whether the code runs inside a transform of `torch.func` (e.g.
    `vmap`, the gradient of a compiled step), where autograd does not
    reach."""
    return _functional or torch._C._functorch.maybe_current_level() is not None


def _autograd(u: torch.Tensor, x: torch.Tensor, cotangent: torch.Tensor) -> torch.Tensor:
    """The vector-Jacobian product by autograd, keeping the graph for higher
    derivatives; zeros where u does not depend on x."""
    if not u.requires_grad:
        return torch.zeros_like(x)
    result = torch.autograd.grad(u, x, cotangent, create_graph=True, retain_graph=True, allow_unused=True)[0]
    return torch.zeros_like(x) if result is None else result


#: Marks an input of `_WithRule` kept among the saved tensors.
_SAVED = object()


class _WithRule(torch.autograd.Function):
    """A function with its own derivative rule (`custom_vjp`); the rule runs
    on the saved inputs and outputs, so autograd differentiates it again."""

    @staticmethod
    def forward(f, vjp, *inputs):
        return f(*inputs)

    @staticmethod
    def setup_context(ctx, inputs, output):
        _, vjp, *values = inputs
        outputs = output if isinstance(output, tuple) else (output,)
        tensors = [v for v in values if isinstance(v, torch.Tensor)]
        ctx.save_for_backward(*tensors, *outputs)
        ctx.vjp = vjp
        ctx.values = [_SAVED if isinstance(v, torch.Tensor) else v for v in values]
        ctx.single = not isinstance(output, tuple)

    @staticmethod
    def backward(ctx, *cotangents):
        saved = list(ctx.saved_tensors)
        inputs = tuple(saved.pop(0) if v is _SAVED else v for v in ctx.values)
        outputs, given = (saved[0], cotangents[0]) if ctx.single else (tuple(saved), cotangents)
        grads = ctx.vjp(inputs, outputs, given)
        return (None, None, *(
            None if not isinstance(x, torch.Tensor) or not x.is_floating_point() and not x.is_complex() else g
            for x, g in zip(inputs, grads)
        ))
