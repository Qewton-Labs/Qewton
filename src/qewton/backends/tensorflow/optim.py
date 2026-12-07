import gc
import math
from collections.abc import Callable
from typing import Any

import tensorflow as tf

from qewton.backends.optim import OptimBackend

#: Evaluates the summed losses at parameter values: (total, gradients).
Evaluate = Callable[[list], tuple[tf.Tensor, list]]


class TensorflowOptimizer:
    """An optimizer for a list of parameter values, with torch's formulas.

    The values are tensors; a step evaluates the losses through `evaluate`
    and returns new values. Complex values are optimized as pairs of real
    and imaginary part, as torch's optimizers do (`view_as_real`). The
    optimizer's own state (moments) lives in `tf.Variable`s, updated in
    place by a `tf.function`, so a step allocates only the new values.
    `learning_rate` may change between steps (schedules).
    """

    def __init__(self, values: list, lr: float) -> None:
        self.learning_rate = lr
        self.base_lr = lr
        self.steps = 0

    def step(self, values: list, evaluate: Evaluate) -> list:
        raise NotImplementedError


class TensorflowAdam(TensorflowOptimizer):
    """torch's Adam (AMSGrad with `amsgrad`; `weight_decay` added to the
    gradient, L2)."""

    def __init__(self, values: list, lr: float, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, amsgrad: bool = False) -> None:
        super().__init__(values, lr)
        self.betas, self.eps, self.weight_decay, self.amsgrad = betas, eps, weight_decay, amsgrad
        reals = [_as_real(v) for v in values]
        self.m = [tf.Variable(tf.zeros_like(r), trainable=False) for r in reals]
        self.v = [tf.Variable(tf.zeros_like(r), trainable=False) for r in reals]
        self.v_max = [tf.Variable(tf.zeros_like(r), trainable=False) for r in reals] if amsgrad else []

    def step(self, values: list, evaluate: Evaluate) -> list:
        _, gradients = evaluate(values)
        self.steps += 1
        reals = self._update(
            [_as_real(v) for v in values], [_as_real(g) for g in gradients],
            tf.constant(self.learning_rate, tf.float64), tf.constant(self.steps, tf.float64),
        )
        return [_like(r, v) for r, v in zip(reals, values)]

    @tf.function
    def _update(self, reals, gradients, lr, step):
        beta1, beta2 = self.betas
        step_size = lr / (1 - beta1**step)
        correction = tf.sqrt(1 - beta2**step)
        new = []
        for i, (p, g) in enumerate(zip(reals, gradients)):
            if self.weight_decay:
                g = g + self.weight_decay * p
            m = self.m[i].assign(self.m[i] + (1 - beta1) * (g - self.m[i]))
            v = self.v[i].assign(beta2 * self.v[i] + (1 - beta2) * g * g)
            if self.amsgrad:
                v = self.v_max[i].assign(tf.maximum(self.v_max[i], v))
            denominator = tf.sqrt(v) / tf.cast(correction, p.dtype) + self.eps
            new.append(p - tf.cast(step_size, p.dtype) * m / denominator)
        return new


class TensorflowSGD(TensorflowOptimizer):
    """torch's SGD with momentum, dampening, Nesterov momentum and
    `weight_decay` (L2)."""

    def __init__(self, values: list, lr: float, momentum: float = 0.0, dampening: float = 0.0,
                 weight_decay: float = 0.0, nesterov: bool = False) -> None:
        super().__init__(values, lr)
        self.momentum, self.dampening = momentum, dampening
        self.weight_decay, self.nesterov = weight_decay, nesterov
        self.buffers = [tf.Variable(tf.zeros_like(_as_real(v)), trainable=False) for v in values] if momentum else []

    def step(self, values: list, evaluate: Evaluate) -> list:
        _, gradients = evaluate(values)
        self.steps += 1
        reals = self._update([_as_real(v) for v in values], [_as_real(g) for g in gradients],
                             tf.constant(self.learning_rate, tf.float64), self.steps == 1)
        return [_like(r, v) for r, v in zip(reals, values)]

    @tf.function
    def _update(self, reals, gradients, lr, first: bool):
        new = []
        for i, (p, g) in enumerate(zip(reals, gradients)):
            if self.weight_decay:
                g = g + self.weight_decay * p
            if self.momentum:
                # the first step starts the buffer with the gradient
                buffer = g if first else self.momentum * self.buffers[i] + (1 - self.dampening) * g
                buffer = self.buffers[i].assign(buffer)
                g = g + self.momentum * buffer if self.nesterov else buffer
            new.append(p - tf.cast(lr, p.dtype) * g)
        return new


class TensorflowLBFGS(TensorflowOptimizer):
    """torch's L-BFGS: up to `max_iter` updates per step along the direction
    of the two-loop recursion, with steps of the learning rate or a strong
    Wolfe line search (`line_search_fn="strong_wolfe"`), and torch's
    tolerances. Every evaluation of the losses, also in the line search,
    passes its states on (as torch's closure)."""

    def __init__(self, values: list, lr: float = 1.0, max_iter: int = 20, max_eval: int | None = None,
                 tolerance_grad: float = 1e-7, tolerance_change: float = 1e-9, history_size: int = 100,
                 line_search_fn: str | None = None) -> None:
        super().__init__(values, lr)
        if line_search_fn not in (None, "strong_wolfe"):
            raise ValueError(f"TensorflowOptimBackend does not support the line search {line_search_fn!r}.")
        self.max_iter = max_iter
        self.max_eval = max_iter * 5 // 4 if max_eval is None else max_eval
        self.tolerance_grad, self.tolerance_change = tolerance_grad, tolerance_change
        self.history_size, self.line_search_fn = history_size, line_search_fn
        self.state: dict[str, Any] = {"func_evals": 0, "n_iter": 0}

    def step(self, values: list, evaluate: Evaluate) -> list:
        shapes = [_as_real(v).shape for v in values]

        def unflat(flat: tf.Tensor) -> list:
            parts = tf.split(flat, [s.num_elements() for s in shapes])
            return [_like(tf.reshape(p, s), v) for p, s, v in zip(parts, shapes, values)]

        def loss_and_grad(flat: tf.Tensor) -> tuple[float, tf.Tensor]:
            total, gradients = evaluate(unflat(flat))
            return float(total), _flat(gradients)

        x = _flat(values)
        x = _lbfgs_step(self, x, loss_and_grad)
        return unflat(x)


def _lbfgs_step(opt: TensorflowLBFGS, x: tf.Tensor, loss_and_grad) -> tf.Tensor:
    """One step of torch's L-BFGS on the flat parameters x; returns them after it."""
    state, lr = opt.state, opt.learning_rate
    loss, flat_grad = loss_and_grad(x)
    current_evals = 1
    state["func_evals"] += 1
    if _max_abs(flat_grad) <= opt.tolerance_grad:
        return x
    d, t = state.get("d"), state.get("t")
    old_dirs, old_stps, ro = state.get("old_dirs"), state.get("old_stps"), state.get("ro")
    H_diag, prev_flat_grad = state.get("H_diag"), state.get("prev_flat_grad")
    prev_loss = state.get("prev_loss")
    n_iter = 0
    while n_iter < opt.max_iter:
        n_iter += 1
        state["n_iter"] += 1
        if state["n_iter"] == 1:
            d = -flat_grad
            old_dirs, old_stps, ro, H_diag = [], [], [], 1.0
        else:
            y = flat_grad - prev_flat_grad
            s = d * t
            ys = _dot(y, s)
            if ys > 1e-10:
                if len(old_dirs) == opt.history_size:
                    old_dirs.pop(0)
                    old_stps.pop(0)
                    ro.pop(0)
                old_dirs.append(y)
                old_stps.append(s)
                ro.append(1.0 / ys)
                H_diag = ys / _dot(y, y)
            al = [0.0] * len(old_dirs)
            q = -flat_grad
            for i in range(len(old_dirs) - 1, -1, -1):
                al[i] = _dot(old_stps[i], q) * ro[i]
                q = q - al[i] * old_dirs[i]
            d = r = q * H_diag
            for i in range(len(old_dirs)):
                be_i = _dot(old_dirs[i], r) * ro[i]
                r = r + (al[i] - be_i) * old_stps[i]
            d = r
        prev_flat_grad = flat_grad
        prev_loss = loss
        t = min(1.0, 1.0 / float(tf.reduce_sum(tf.abs(flat_grad)))) * lr if state["n_iter"] == 1 else lr
        gtd = _dot(flat_grad, d)
        if gtd > -opt.tolerance_change:
            break
        ls_func_evals = 0
        if opt.line_search_fn is not None:
            def directional(x0, step, direction):
                return loss_and_grad(x0 + step * direction)

            loss, flat_grad, t, ls_func_evals = _strong_wolfe(
                directional, x, t, d, loss, flat_grad, gtd, max_ls=opt.max_eval - current_evals)
            x = x + t * d
            opt_cond = _max_abs(flat_grad) <= opt.tolerance_grad
        else:
            x = x + t * d
            opt_cond = False
            if n_iter != opt.max_iter:
                loss, flat_grad = loss_and_grad(x)
                opt_cond = _max_abs(flat_grad) <= opt.tolerance_grad
                ls_func_evals = 1
        current_evals += ls_func_evals
        state["func_evals"] += ls_func_evals
        if n_iter == opt.max_iter or current_evals >= opt.max_eval or opt_cond:
            break
        if _max_abs(d * t) <= opt.tolerance_change or abs(loss - prev_loss) < opt.tolerance_change:
            break
    state.update(d=d, t=t, old_dirs=old_dirs, old_stps=old_stps, ro=ro, H_diag=H_diag,
                 prev_flat_grad=prev_flat_grad, prev_loss=prev_loss)
    return x


def _cubic_interpolate(x1, f1, g1, x2, f2, g2, bounds=None):
    """The minimum of the cubic through two points with their derivatives,
    within `bounds` (torch's)."""
    xmin_bound, xmax_bound = bounds if bounds is not None else ((x1, x2) if x1 <= x2 else (x2, x1))
    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    d2_square = d1**2 - g1 * g2
    if d2_square >= 0:
        d2 = math.sqrt(d2_square)
        if x1 <= x2:
            min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
        else:
            min_pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
        return min(max(min_pos, xmin_bound), xmax_bound)
    return (xmin_bound + xmax_bound) / 2.0


def _strong_wolfe(obj_func, x, t, d, f, g, gtd, c1=1e-4, c2=0.9, tolerance_change=1e-9, max_ls=25):
    """torch's strong Wolfe line search along d from x; returns the loss,
    the gradient and the step at its end, and the number of evaluations."""
    d_norm = _max_abs(d)
    f_new, g_new = obj_func(x, t, d)
    ls_func_evals = 1
    gtd_new = _dot(g_new, d)
    t_prev, f_prev, g_prev, gtd_prev = 0, f, g, gtd
    done = False
    ls_iter = 0
    while ls_iter < max_ls:
        if f_new > (f + c1 * t * gtd) or (ls_iter > 1 and f_new >= f_prev):
            bracket, bracket_f = [t_prev, t], [f_prev, f_new]
            bracket_g, bracket_gtd = [g_prev, g_new], [gtd_prev, gtd_new]
            break
        if abs(gtd_new) <= -c2 * gtd:
            bracket, bracket_f, bracket_g = [t], [f_new], [g_new]
            done = True
            break
        if gtd_new >= 0:
            bracket, bracket_f = [t_prev, t], [f_prev, f_new]
            bracket_g, bracket_gtd = [g_prev, g_new], [gtd_prev, gtd_new]
            break
        min_step = t + 0.01 * (t - t_prev)
        max_step = t * 10
        tmp = t
        t = _cubic_interpolate(t_prev, f_prev, gtd_prev, t, f_new, gtd_new, bounds=(min_step, max_step))
        t_prev, f_prev, g_prev, gtd_prev = tmp, f_new, g_new, gtd_new
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = _dot(g_new, d)
        ls_iter += 1
    if ls_iter == max_ls:
        bracket, bracket_f, bracket_g = [0, t], [f, f_new], [g, g_new]
        bracket_gtd = [gtd, gtd_new]
    insuf_progress = False
    low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[-1] else (1, 0)
    while not done and ls_iter < max_ls:
        if abs(bracket[1] - bracket[0]) * d_norm < tolerance_change:
            break
        t = _cubic_interpolate(bracket[0], bracket_f[0], bracket_gtd[0], bracket[1], bracket_f[1], bracket_gtd[1])
        eps = 0.1 * (max(bracket) - min(bracket))
        if min(max(bracket) - t, t - min(bracket)) < eps:
            if insuf_progress or t >= max(bracket) or t <= min(bracket):
                t = max(bracket) - eps if abs(t - max(bracket)) < abs(t - min(bracket)) else min(bracket) + eps
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = _dot(g_new, d)
        ls_iter += 1
        if f_new > (f + c1 * t * gtd) or f_new >= bracket_f[low_pos]:
            bracket[high_pos], bracket_f[high_pos] = t, f_new
            bracket_g[high_pos], bracket_gtd[high_pos] = g_new, gtd_new
            low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
        else:
            if abs(gtd_new) <= -c2 * gtd:
                done = True
            elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0:
                bracket[high_pos], bracket_f[high_pos] = bracket[low_pos], bracket_f[low_pos]
                bracket_g[high_pos], bracket_gtd[high_pos] = bracket_g[low_pos], bracket_gtd[low_pos]
            bracket[low_pos], bracket_f[low_pos] = t, f_new
            bracket_g[low_pos], bracket_gtd[low_pos] = g_new, gtd_new
    return bracket_f[low_pos], bracket_g[low_pos], bracket[low_pos], ls_func_evals


class TensorflowSchedule:
    """A learning rate schedule of a `TensorflowOptimizer`: after `k` steps
    the learning rate is `rate(base_lr, k)`."""

    def __init__(self, optimizer: TensorflowOptimizer, rate: Callable[[float, int], float]):
        self.optimizer = optimizer
        self.rate = rate
        self.steps = 0

    def step(self) -> None:
        self.steps += 1
        self.optimizer.learning_rate = self.rate(self.optimizer.base_lr, self.steps)


class TensorflowOptimBackend(OptimBackend[tf.Tensor]):
    """Optimization with torch's algorithms in TensorFlow: the parameter
    values are tensors, a step differentiates the summed losses as a
    function of them (`GradientTape`) and returns the new values. Options
    take torch's names (`betas`, `weight_decay`, `momentum`, `max_iter`, ...)."""

    @staticmethod
    def adam(parameters: list, lr: float, **options: Any) -> TensorflowAdam:
        return TensorflowAdam(parameters, lr, **_without_implementation(options))

    @staticmethod
    def sgd(parameters: list, lr: float, **options: Any) -> TensorflowSGD:
        return TensorflowSGD(parameters, lr, **_without_implementation(options))

    @staticmethod
    def lbfgs(parameters: list, lr: float, **options: Any) -> TensorflowLBFGS:
        return TensorflowLBFGS(parameters, lr, **options)

    @staticmethod
    def step_lr(optimizer: TensorflowOptimizer, step_size: int, gamma: float) -> TensorflowSchedule:
        return TensorflowSchedule(optimizer, lambda lr, k: lr * gamma ** (k // step_size))

    @staticmethod
    def exponential_lr(optimizer: TensorflowOptimizer, gamma: float) -> TensorflowSchedule:
        return TensorflowSchedule(optimizer, lambda lr, k: lr * gamma**k)

    @staticmethod
    def cosine_annealing_lr(optimizer: TensorflowOptimizer, T_max: int, eta_min: float = 0.0) -> TensorflowSchedule:
        return TensorflowSchedule(
            optimizer, lambda lr, k: eta_min + (lr - eta_min) * (1 + math.cos(math.pi * k / T_max)) / 2
        )

    @staticmethod
    def optimization_step(
        optimizer: TensorflowOptimizer, values: list, states: list, losses_of: Callable
    ) -> tuple[dict[str, tf.Tensor], list, list]:
        last: dict[str, tf.Tensor] = {}
        current = list(states)

        def evaluate(values: list) -> tuple[tf.Tensor, list]:
            with tf.GradientTape() as tape:
                for value in values:
                    if value.dtype.is_floating or value.dtype.is_complex:
                        tape.watch(value)
                losses, new_states = losses_of(values, current)
                total = sum(losses.values())
            gradients = tape.gradient(total, values, unconnected_gradients=tf.UnconnectedGradients.ZERO)
            last.clear()
            last.update(losses)
            current[:] = [tf.stop_gradient(state) for state in new_states]
            return total, gradients

        values = optimizer.step(list(values), evaluate)
        return dict(last), values, current

    @staticmethod
    def scheduler_step(scheduler: TensorflowSchedule) -> None:
        scheduler.step()

    @staticmethod
    def cleanup() -> None:
        gc.collect()


def _without_implementation(options: dict[str, Any]) -> dict[str, Any]:
    """`options` without torch's choices of implementation (`fused`,
    `foreach`), which do not apply."""
    return {k: v for k, v in options.items() if k not in ("fused", "foreach")}


def _as_real(value: tf.Tensor) -> tf.Tensor:
    """A complex value as real tensor with real and imaginary part in a last
    axis of 2; a real value unchanged."""
    if value.dtype.is_complex:
        return tf.stack([tf.math.real(value), tf.math.imag(value)], axis=-1)
    return value


def _like(real: tf.Tensor, value: tf.Tensor) -> tf.Tensor:
    """`real` (from `_as_real`) in the dtype of `value`."""
    if value.dtype.is_complex:
        return tf.complex(real[..., 0], real[..., 1])
    return real


def _flat(values: list) -> tf.Tensor:
    return tf.concat([tf.reshape(_as_real(v), (-1,)) for v in values], axis=0)


def _dot(a: tf.Tensor, b: tf.Tensor) -> float:
    return float(tf.tensordot(a, b, 1))


def _max_abs(a: tf.Tensor) -> float:
    return float(tf.reduce_max(tf.abs(a)))
