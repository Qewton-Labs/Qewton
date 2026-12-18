"""torch's L-BFGS for every backend, on the `math` protocol.

The algorithm and its strong Wolfe line search follow
`torch.optim.LBFGS` line by line, on the parameters as one flat vector;
every evaluation of the losses (also in the line search) is a call of
the given function, so a backend runs its own compiled steps without
tracing the search. The arithmetic of an update (the history and the
two-loop recursion, `LBFGS.direction`) is one function on arrays of fixed
shape, which a backend may compile. TensorFlow and JAX optimize with it,
so all backends take the same steps.
"""

from __future__ import annotations

import math as _math
from collections.abc import Callable
from typing import Any


class LBFGS:
    """torch's L-BFGS: up to `max_iter` updates per step along the
    direction of the two-loop recursion, with steps of the learning rate or
    a strong Wolfe line search (`line_search_fn="strong_wolfe"`), at most
    `max_eval` evaluations per step, and torch's tolerances. `learning_rate`
    may change between steps (schedules).

    Args:
        math: The `math` protocol of the backend of the parameters.
        lr: The learning rate.
        max_iter, max_eval, tolerance_grad, tolerance_change, history_size,
        line_search_fn: As in `torch.optim.LBFGS`.
        compile: Compiles `direction` (e.g. `jax.jit`); None runs it op by
            op. Its history holds `history_size` entries of the size of the
            parameters, unused ones zero.
    """

    def __init__(self, math: Any, lr: float = 1.0, max_iter: int = 20, max_eval: int | None = None,
                 tolerance_grad: float = 1e-7, tolerance_change: float = 1e-9, history_size: int = 100,
                 line_search_fn: str | None = None,
                 compile: Callable[[Callable], Callable] | None = None) -> None:
        if line_search_fn not in (None, "strong_wolfe"):
            raise ValueError(f"L-BFGS has no line search {line_search_fn!r}.")
        self.math = math
        self.learning_rate = lr
        self.base_lr = lr
        self.max_iter = max_iter
        self.max_eval = max_iter * 5 // 4 if max_eval is None else max_eval
        self.tolerance_grad, self.tolerance_change = tolerance_grad, tolerance_change
        self.history_size, self.line_search_fn = history_size, line_search_fn
        self.state: dict[str, Any] = {"func_evals": 0, "n_iter": 0}
        self._direction = self.direction if compile is None else compile(self.direction)

    def direction(self, flat_grad: Any, prev_flat_grad: Any, s: Any, old_dirs: Any, old_stps: Any, ro: Any,
                  H_diag: Any) -> tuple[Any, ...]:
        """The arithmetic of an update after the first: the history with
        the last step `s` and its change of the gradient (if their product
        exceeds 1e-10; the oldest entry leaves a full history), and the
        direction of the two-loop recursion from it. `old_dirs`,
        `old_stps` (`history_size` × parameters) and `ro` hold the history
        oldest first, unused entries zero. Returns the direction, the
        history (`old_dirs`, `old_stps`, `ro`, `H_diag`) and the
        directional derivative of the gradient along the direction."""
        math = self.math
        y = flat_grad - prev_flat_grad
        ys = math.sum(y * s)
        taken = ys > 1e-10

        def added(history, entry):
            return math.where(taken, math.concatenate([history[1:], math.expand_dims(entry, 0)]), history)

        old_dirs, old_stps = added(old_dirs, y), added(old_stps, s)
        ro = added(ro, 1.0 / ys)
        H_diag = math.where(taken, ys / math.sum(y * y), H_diag)
        size = self.history_size
        al = [None] * size
        q = -flat_grad
        for i in range(size - 1, -1, -1):
            al[i] = math.sum(old_stps[i] * q) * ro[i]
            q = q - al[i] * old_dirs[i]
        r = q * H_diag
        for i in range(size):
            be_i = math.sum(old_dirs[i] * r) * ro[i]
            r = r + (al[i] - be_i) * old_stps[i]
        return r, old_dirs, old_stps, ro, H_diag, math.sum(flat_grad * r)

    def exported_state(self, to_numpy: Callable[[Any], Any]) -> dict:
        """The state in torch's terms (`OptimBackend.state_of`), with the
        vectors of the backend made NumPy arrays by `to_numpy`."""
        from qewton.backends.optim import lbfgs_history_to_lists

        state = self.state
        exported = {"kind": "lbfgs", "func_evals": int(state["func_evals"]), "n_iter": int(state["n_iter"])}
        if state.get("d") is not None:
            old_dirs, old_stps, ro = lbfgs_history_to_lists(
                to_numpy(state["old_dirs"]), to_numpy(state["old_stps"]), to_numpy(state["ro"]))
            exported.update(d=to_numpy(state["d"]), t=float(state["t"]), old_dirs=old_dirs,
                            old_stps=old_stps, ro=ro, H_diag=float(to_numpy(state["H_diag"])),
                            prev_flat_grad=to_numpy(state["prev_flat_grad"]),
                            prev_loss=float(state["prev_loss"]))
        return exported

    def load_exported_state(self, state: dict, build: Callable[[Any], Any]) -> None:
        """Take a state in torch's terms (`OptimBackend.load_state`), its
        arrays made vectors of the backend by `build`."""
        import numpy as np

        from qewton.backends.optim import lbfgs_history_to_arrays

        self.state = {"func_evals": int(state["func_evals"]), "n_iter": int(state["n_iter"])}
        if state.get("d") is not None:
            d = np.asarray(state["d"])
            old_dirs, old_stps, ro = lbfgs_history_to_arrays(
                state["old_dirs"], state["old_stps"], state["ro"], self.history_size, d.size, d.dtype)
            self.state.update(d=build(d), t=float(state["t"]), old_dirs=build(old_dirs),
                              old_stps=build(old_stps), ro=build(ro),
                              H_diag=build(np.asarray(state["H_diag"], d.dtype)),
                              prev_flat_grad=build(np.asarray(state["prev_flat_grad"])),
                              prev_loss=float(state["prev_loss"]))

    def update(self, x: Any, loss_and_grad: Callable[[Any], tuple[float, Any]]) -> Any:
        """One step on the flat parameters `x` (a vector of the backend),
        with `loss_and_grad(x)` giving the loss (a float) and the flat
        gradient; returns the parameters after it."""
        opt, math = self, self.math
        state, lr = opt.state, opt.learning_rate
        loss, flat_grad = loss_and_grad(x)
        current_evals = 1
        state["func_evals"] += 1
        if _max_abs(math, flat_grad) <= opt.tolerance_grad:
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
                old_dirs = old_stps = math.broadcast_to(math.zeros_like(flat_grad),
                                                        (opt.history_size, *math.shape(flat_grad)))
                ro = math.broadcast_to(math.zeros_like(flat_grad[:1]), (opt.history_size,))
                H_diag = math.ones_like(flat_grad[0])
                gtd = _dot(math, flat_grad, d)
            else:
                d, old_dirs, old_stps, ro, H_diag, gtd = self._direction(
                    flat_grad, prev_flat_grad, d * t, old_dirs, old_stps, ro, H_diag)
                gtd = float(gtd)
            prev_flat_grad = flat_grad
            prev_loss = loss
            t = min(1.0, 1.0 / float(math.sum(math.abs(flat_grad)))) * lr if state["n_iter"] == 1 else lr
            if gtd > -opt.tolerance_change:
                break
            ls_func_evals = 0
            if opt.line_search_fn is not None:
                def directional(x0, step, direction):
                    return loss_and_grad(x0 + step * direction)

                loss, flat_grad, t, ls_func_evals = _strong_wolfe(
                    math, directional, x, t, d, loss, flat_grad, gtd, max_ls=opt.max_eval - current_evals)
                x = x + t * d
                opt_cond = _max_abs(math, flat_grad) <= opt.tolerance_grad
            else:
                x = x + t * d
                opt_cond = False
                if n_iter != opt.max_iter:
                    loss, flat_grad = loss_and_grad(x)
                    opt_cond = _max_abs(math, flat_grad) <= opt.tolerance_grad
                    ls_func_evals = 1
            current_evals += ls_func_evals
            state["func_evals"] += ls_func_evals
            if n_iter == opt.max_iter or current_evals >= opt.max_eval or opt_cond:
                break
            if _max_abs(math, d * t) <= opt.tolerance_change or abs(loss - prev_loss) < opt.tolerance_change:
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
        d2 = _math.sqrt(d2_square)
        if x1 <= x2:
            min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
        else:
            min_pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
        return min(max(min_pos, xmin_bound), xmax_bound)
    return (xmin_bound + xmax_bound) / 2.0


def _strong_wolfe(math, obj_func, x, t, d, f, g, gtd, c1=1e-4, c2=0.9, tolerance_change=1e-9, max_ls=25):
    """torch's strong Wolfe line search along d from x; returns the loss,
    the gradient and the step at its end, and the number of evaluations."""
    d_norm = _max_abs(math, d)
    f_new, g_new = obj_func(x, t, d)
    ls_func_evals = 1
    gtd_new = _dot(math, g_new, d)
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
        gtd_new = _dot(math, g_new, d)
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
        gtd_new = _dot(math, g_new, d)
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


def _dot(math, a, b) -> float:
    return float(math.sum(a * b))


def _max_abs(math, a) -> float:
    return float(math.max(math.abs(a)))
