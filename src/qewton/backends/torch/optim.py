import contextlib
import gc
import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch.profiler import record_function

import numpy as np

from qewton.backends.optim import (
    AdamState, Compilation, LBFGSState, OptimBackend, OptimizerState, RunInputs, SGDState, StepFunction,
    check_state)
from qewton.backends.profile import Component, Scope
from qewton.backends.torch.profile import TorchProfileBackend, TorchTrace, replay_scope, template_scope
from qewton.backends.torch.grad import TorchGradBackend
from qewton.backends.torch.parallel import TorchParallelBackend
from qewton.backends.torch.random import TorchRandomBackend


class TorchOptimBackend(OptimBackend[torch.Tensor]):
    """Optimization with `torch.optim`: the parameter values are torch's leaf
    tensors, differentiated by `backward` and updated in place.

    Adam and SGD update all parameters in one fused kernel (`fused=True`)
    when every parameter is a floating tensor on a GPU, unless `fused` or
    `foreach` is given."""

    @staticmethod
    def adam(parameters: list, lr: float, **options: Any) -> torch.optim.Optimizer:
        return torch.optim.Adam(parameters, lr, **_fused_if_possible(parameters, options))

    @staticmethod
    def sgd(parameters: list, lr: float, **options: Any) -> torch.optim.Optimizer:
        return torch.optim.SGD(parameters, lr, **_fused_if_possible(parameters, options))

    @staticmethod
    def lbfgs(parameters: list, lr: float, **options: Any) -> torch.optim.Optimizer:
        return torch.optim.LBFGS(parameters, lr, **options)

    @staticmethod
    def step_lr(optimizer: Any, step_size: int, gamma: float) -> Any:
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size, gamma)

    @staticmethod
    def exponential_lr(optimizer: Any, gamma: float) -> Any:
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma)

    @staticmethod
    def cosine_annealing_lr(optimizer: Any, T_max: int, eta_min: float = 0.0) -> Any:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max, eta_min)

    @staticmethod
    def step_function(optimizer: torch.optim.Optimizer, losses_of: Callable,
                      compilation: Compilation) -> StepFunction:
        """On a GPU, `STEP` compiles the gradient and records it with the
        update as a CUDA graph (:class:`TorchCompiledStep`), `REGIONS`
        records the step as it runs (:class:`TorchGraphStep`); else the step
        runs eagerly (:class:`TorchStep`)."""
        eager = TorchStep(optimizer, losses_of)
        on_gpu = all(p.is_cuda for group in optimizer.param_groups for p in group["params"])
        if compilation is Compilation.NONE or not on_gpu:
            return eager
        if compilation is Compilation.STEP:
            return TorchCompiledStep(optimizer, losses_of, eager)
        return TorchGraphStep(optimizer, losses_of, eager)

    @staticmethod
    def state_size(optimizer: torch.optim.Optimizer) -> int:
        def size(state: Any) -> int:
            if isinstance(state, torch.Tensor):
                return state.nelement() * state.element_size()
            if isinstance(state, dict):
                return sum(size(v) for v in state.values())
            if isinstance(state, (list, tuple)):
                return sum(size(v) for v in state)
            return 0
        return size(list(optimizer.state.values()))

    @staticmethod
    def state_of(optimizer: torch.optim.Optimizer) -> OptimizerState:
        params = _parameters_of(optimizer)
        if isinstance(optimizer, torch.optim.LBFGS):
            state = optimizer.state.get(params[0], {})
            exported = LBFGSState(func_evals=int(state.get("func_evals", 0)), n_iter=int(state.get("n_iter", 0)))
            if state.get("d") is not None:
                exported.d, exported.t = _array(state["d"]), float(state["t"])
                exported.old_dirs = [_array(x) for x in state["old_dirs"]]
                exported.old_stps = [_array(x) for x in state["old_stps"]]
                exported.ro = [float(r) for r in state["ro"]]
                exported.H_diag = float(state["H_diag"])
                exported.prev_flat_grad = _array(state["prev_flat_grad"])
                exported.prev_loss = float(state["prev_loss"])
            return exported
        states = [optimizer.state.get(p, {}) for p in params]
        if isinstance(optimizer, torch.optim.Adam):
            started = [s for s in states if "exp_avg" in s]
            if not started:
                return AdamState()
            # torch keeps no moments of a parameter that never got a gradient;
            # in torch's terms they are zero, as in the other backends
            moment = lambda s, p, key: _array(s[key] if key in s else torch.zeros_like(p))  # noqa: E731
            amsgrad = optimizer.param_groups[0]["amsgrad"]
            return AdamState(
                step=int(started[0]["step"]),
                exp_avg=[moment(s, p, "exp_avg") for s, p in zip(states, params)],
                exp_avg_sq=[moment(s, p, "exp_avg_sq") for s, p in zip(states, params)],
                max_exp_avg_sq=([moment(s, p, "max_exp_avg_sq") for s, p in zip(states, params)]
                                if amsgrad else None),
            )
        if isinstance(optimizer, torch.optim.SGD):
            buffers = [s.get("momentum_buffer") for s in states]
            if all(b is None for b in buffers):
                return SGDState()
            return SGDState([None if b is None else _array(b) for b in buffers])
        raise TypeError(f"No state of {type(optimizer).__name__} in torch's terms.")

    @staticmethod
    def load_state(optimizer: torch.optim.Optimizer, state: OptimizerState, values: list) -> None:
        del values  # the optimizer holds the parameters; `load_state_dict` places the state on them
        params = _parameters_of(optimizer)
        expected = (LBFGSState if isinstance(optimizer, torch.optim.LBFGS)
                    else AdamState if isinstance(optimizer, torch.optim.Adam) else SGDState)
        check_state(state, expected, [tuple(_real(p).shape) for p in params])
        loaded: dict = {}
        if isinstance(state, LBFGSState):
            first = params[0]
            loaded[0] = {"func_evals": state.func_evals, "n_iter": state.n_iter}
            if state.started:
                flat = lambda a: torch.as_tensor(np.asarray(a), device=first.device)  # noqa: E731
                loaded[0].update(
                    d=flat(state.d), t=state.t,
                    old_dirs=[flat(x) for x in state.old_dirs],
                    old_stps=[flat(x) for x in state.old_stps],
                    ro=[flat(np.asarray(r, state.d.dtype)) for r in state.ro],
                    H_diag=flat(np.asarray(state.H_diag, state.d.dtype)),
                    prev_flat_grad=flat(state.prev_flat_grad), prev_loss=state.prev_loss)
        elif isinstance(state, AdamState) and state.exp_avg is not None:
            for i, p in enumerate(params):
                entry = {"step": torch.tensor(float(state.step), dtype=torch.float32),
                         "exp_avg": _like(state.exp_avg[i], p),
                         "exp_avg_sq": _like(state.exp_avg_sq[i], p)}
                if optimizer.param_groups[0]["amsgrad"]:
                    maximum = state.max_exp_avg_sq
                    entry["max_exp_avg_sq"] = (_like(maximum[i], p) if maximum is not None
                                               else entry["exp_avg_sq"].clone())
                loaded[i] = entry
        elif isinstance(state, SGDState) and state.momentum_buffer is not None:
            for i, (p, buffer) in enumerate(zip(params, state.momentum_buffer)):
                if buffer is not None:
                    loaded[i] = {"momentum_buffer": _like(buffer, p)}
        optimizer.load_state_dict({"state": loaded, "param_groups": optimizer.state_dict()["param_groups"]})

    @staticmethod
    def schedule_steps(scheduler: Any) -> int:
        return scheduler.last_epoch

    @staticmethod
    def set_schedule_steps(scheduler: Any, steps: int) -> None:
        scheduler.last_epoch = steps
        rates = scheduler._get_closed_form_lr()
        for group, rate in zip(scheduler.optimizer.param_groups, rates):
            if isinstance(group["lr"], torch.Tensor):  # a learning rate recorded in a CUDA graph
                group["lr"].fill_(float(rate))
            else:
                group["lr"] = float(rate)
        scheduler._last_lr = [float(rate) for rate in rates]

    @staticmethod
    def cleanup() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()


class TorchStep(StepFunction):
    """A step of a torch optimizer, eagerly: the optimizer calls a closure
    evaluating the losses and differentiating their sum (`backward`);
    L-BFGS calls it repeatedly, every evaluation starting from the states
    of the previous one; other optimizers get it called before their
    update. The optimizer updates its parameters in place;
    values given other than them (set from outside) are copied into them
    first (`hold`)."""

    def __init__(self, optimizer: torch.optim.Optimizer, losses_of: Callable) -> None:
        super().__init__()
        self.optimizer, self.losses_of = optimizer, losses_of
        self.parameters = [p for group in optimizer.param_groups for p in group["params"]]
        self._lbfgs = isinstance(optimizer, torch.optim.LBFGS)

    def hold(self, values: list) -> list:
        """The optimizer's parameters, holding `values`."""
        with torch.no_grad():
            for parameter, value in zip(self.parameters, values, strict=True):
                if value is not parameter:
                    parameter.copy_(value)
        return self.parameters

    def __call__(self, values: list, states: list, inputs) -> tuple[dict, list, list]:
        values = self.hold(values)
        last: dict[str, torch.Tensor] = {}
        current = list(states)

        def closure() -> torch.Tensor:
            with TorchProfileBackend.scope(Scope(Component.GRADIENT)):
                self.optimizer.zero_grad()
                losses, new_states = self.losses_of(values, current, inputs)
                last.clear()
                last.update(losses)
                current[:] = [state.detach() for state in new_states]
                total = sum(last.values())
                total.backward(inputs=_differentiated(values))
                _average_gradients(values)
            return total

        if not self._lbfgs:
            closure()
        with TorchProfileBackend.scope(Scope(Component.OPTIMIZER)):
            self.optimizer.step(closure if self._lbfgs else None)
        return {name: loss.detach() for name, loss in last.items()}, values, current


class TorchGraphStep(StepFunction):
    """A step of a torch optimizer recorded once as a CUDA graph and
    replayed: the losses, `backward` and the update run as one call,
    without Python between the kernels.

    The run inputs are read as the backend keeps them:

    - fixed inputs (e.g. data arrays) in place: a recording reads the very
      tensors it was made with, another object gets its own recording;
    - varying tensors on the GPU through tensors of the recording, into
      which they are copied before a replay when they are other objects
      than in the step before (a position each step, the order of the data
      once per epoch);
    - the keys seed the CUDA generator before a replay, and the random
      draws of the recording come from it (one generator for the step,
      where an eager step seeds it per node: the draws differ from those of
      the eager step, as determined by the keys); the generator is restored
      afterwards. On several ranks the rank is part of the seed: a source
      providing its rank's part of the samples draws its own, and so does
      every other random node of the step.

    A recording is made per shape of the inputs and states (e.g. a smaller
    last batch gets its own); the recordings share one memory pool. To
    record, the optimizer gets its learning rate as a tensor (schedules
    fill it in place) and Adam `capturable=True`; one step runs before on
    a side stream to create the optimizer state, and the parameters and
    the optimizer state are reset afterwards (new state to zeros, as torch
    starts it, except that SGD's momentum then starts from zero instead of
    the first gradient, which differs only with `dampening`).

    The recording reads the optimizer's parameters; values given other than
    them are copied into them first (`TorchStep.hold`).

    In a running trace, the first step of each recording runs eagerly, as
    the template whose kernels the replays' kernels are attributed by
    (`TorchTrace`).

    L-BFGS records the evaluation (losses and `backward`), which its loop
    calls as closure. A step that cannot be recorded (e.g. a NumPy node,
    which needs the host, or an input on the CPU) runs eagerly, with a
    warning.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, losses_of: Callable, eager: TorchStep) -> None:
        super().__init__()
        self.optimizer, self.losses_of, self.eager = optimizer, losses_of, eager
        self._lbfgs = isinstance(optimizer, torch.optim.LBFGS)
        self._recordings: dict[tuple, _Recording | None] = {}
        self._pool = None
        if not self._lbfgs:
            for group in optimizer.param_groups:
                device = group["params"][0].device
                group["lr"] = torch.tensor(float(group["lr"]), device=device)
                if "capturable" in group:
                    group["capturable"] = True

    def __call__(self, values: list, states: list, inputs: RunInputs) -> tuple[dict, list, list]:
        values = self.eager.hold(values)
        fixed, varying = _flatten(inputs.fixed), _flatten(inputs.varying)
        signature = (
            tuple(id(t) for t in fixed),
            tuple((t.shape, t.dtype, t.device) if isinstance(t, torch.Tensor) else type(t) for t in varying),
            tuple((s.shape, s.dtype, s.device) for s in states),
        )
        if signature not in self._recordings:
            self._recordings[signature] = self._record(values, states, inputs, fixed, varying)
            self.compilations += self._recordings[signature] is not None
        recording = self._recordings[signature]
        if recording is None:
            return self.eager(values, states, inputs)
        trace = TorchTrace.running
        if trace is None:
            return self._replay(recording, values, states, inputs, varying)
        if id(recording) not in trace.templated:
            trace.templated.add(id(recording))
            with record_function(template_scope(id(recording)).text):
                return self._template(values, states, inputs)
        with record_function(replay_scope(id(recording)).text):
            return self._replay(recording, values, states, inputs, varying)

    def _replay(self, recording: "_Recording", values: list, states: list, inputs: RunInputs,
                varying: list) -> tuple[dict, list, list]:
        """The step replayed from `recording`."""
        with torch.no_grad():  # inputs may be prepared for derivatives
            for index, value in enumerate(varying):
                if recording.last[index] is not value:
                    recording.inputs[index].copy_(value)
                    recording.last[index] = value
            for buffer, state in zip(recording.states, states):
                buffer.copy_(state)
        device, keys = values[0].device, _flatten(inputs.keys)
        if self._lbfgs:
            def closure() -> torch.Tensor:
                # seeded per evaluation: a replay advances the generator, and
                # every evaluation of a step draws what the first drew
                with _seeded(device, keys):
                    recording.graph.replay()
                with torch.no_grad():  # the next evaluation starts from these
                    for buffer, state in zip(recording.states, recording.new_states):
                        buffer.copy_(state)
                return recording.total

            self.optimizer.step(closure)
        else:
            with _seeded(device, keys):
                recording.graph.replay()
        losses = {name: loss.clone() for name, loss in recording.losses.items()}
        return losses, values, [state.clone() for state in recording.new_states]

    def _template(self, values: list, states: list, inputs: RunInputs) -> tuple[dict, list, list]:
        """The step as recorded, run eagerly (the same kernels in the same
        order as a replay)."""
        if self._lbfgs:
            return self.eager(values, states, inputs)
        losses, new_states, _ = self._evaluate(values, states, inputs)
        self._update()
        return losses, values, new_states

    def _evaluate(self, values: list, states: list, inputs) -> tuple[dict, list, torch.Tensor]:
        with TorchProfileBackend.scope(Scope(Component.GRADIENT)):
            self.optimizer.zero_grad(set_to_none=False)
            losses, new_states = self.losses_of(values, states, inputs)
            total = sum(losses.values())
            total.backward(inputs=_differentiated(values))
            _average_gradients(values)
        return {name: loss.detach() for name, loss in losses.items()}, [s.detach() for s in new_states], total.detach()

    def _update(self) -> None:
        with TorchProfileBackend.scope(Scope(Component.OPTIMIZER)):
            self.optimizer.step()

    def _record(self, values: list, states: list, inputs: RunInputs, fixed: list,
                varying: list) -> "_Recording | None":
        outside = [t for t in [*fixed, *states, *varying] if not (isinstance(t, torch.Tensor) and t.is_cuda)]
        if outside:
            warnings.warn(
                "The training step cannot be recorded as CUDA graph and runs eagerly: it reads "
                f"an input that is no tensor on the GPU ({type(outside[0]).__name__}).",
                RuntimeWarning,
                stacklevel=3,
            )
            return None
        buffers = [t.clone() for t in varying]
        state_buffers = [s.clone() for s in states]
        structured = RunInputs(inputs.fixed, _unflatten(inputs.varying, iter(buffers)), inputs.keys)
        update = not self._lbfgs

        def step():
            result = self._evaluate(values, state_buffers, structured)
            if update:
                self._update()
            return result

        reset = _Reset(self.optimizer, values)
        with torch.cuda.device(values[0].device):
            recorded = self._record_on_device(step, reset)
        if recorded is None:
            return None
        graph, (losses, new_states, total) = recorded
        return _Recording(graph, fixed, buffers, list(varying), state_buffers, losses, new_states, total)

    def _record_on_device(self, step, reset) -> tuple | None:
        """The graph of `step` and its results, recorded after one step on
        a side stream; None, with a warning, if it cannot be recorded."""
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(side):
                step()
            torch.cuda.current_stream().wait_stream(side)
            reset()
            graph = torch.cuda.CUDAGraph()
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            with torch.cuda.graph(graph, pool=self._pool):
                results = step()
        except Exception as error:  # what the recording cannot hold runs eagerly
            torch.cuda.synchronize()
            reset()
            while error.__context__ is not None:  # the first error, not those it caused
                error = error.__context__
            warnings.warn(
                f"The training step cannot be recorded as CUDA graph and runs eagerly: "
                f"{str(error).splitlines()[0] if str(error) else type(error).__name__}",
                RuntimeWarning,
                stacklevel=3,
            )
            return None
        return graph, results


class TorchCompiledStep(TorchGraphStep):
    """A :class:`TorchGraphStep` whose gradient is one function compiled by
    `torch.compile`: `torch.func.grad` of the summed losses, with the
    derivatives inside the graph by `torch.func` as well
    (`TorchGradBackend.functional`), as `torch.compile` cannot differentiate
    autograd's derivatives again. The update stays torch's optimizer; both
    are recorded as one CUDA graph.

    The compiled function gets detached parameter values (else autograd
    would keep its intermediate values for a derivative of the gradient)
    and no keys: its random draws come from the CUDA generator the recording
    seeds from them. A step `torch.compile` fails on (e.g. a node it cannot
    trace) is recorded as it runs, with a warning.
    """

    #: Compiled variants (shapes) added to torch's limits per step.
    VARIANTS = 8

    def __init__(self, optimizer: torch.optim.Optimizer, losses_of: Callable, eager: TorchStep) -> None:
        super().__init__(optimizer, losses_of, eager)
        torch._dynamo.config.recompile_limit += self.VARIANTS
        torch._dynamo.config.accumulated_recompile_limit += self.VARIANTS

        trained = [index for index, value in enumerate(eager.parameters) if value.requires_grad]

        def gradient(values: list, states: list, inputs: RunInputs) -> tuple:
            def total(differentiated: list) -> tuple:
                given = list(values)
                for index, value in zip(trained, differentiated):
                    given[index] = value
                losses, new_states = self.losses_of(given, states, inputs)
                return sum(losses.values()), (losses, new_states)

            return torch.func.grad(total, has_aux=True)([values[index] for index in trained])

        # tensors keep their layout: convolutions in channels-last pay off on
        # tensor-core types only, in float32 the conversions cost more; random
        # draws by torch's generators, as eagerly
        self._gradient: Callable | None = torch.compile(
            gradient, fullgraph=True, dynamic=False,
            options={"layout_optimization": False, "fallback_random": True},
        )
        self._compiled_once = False

    def _evaluate(self, values: list, states: list, inputs) -> tuple[dict, list, torch.Tensor]:
        if self._gradient is None:
            return super()._evaluate(values, states, inputs)
        without_keys = RunInputs(inputs.fixed, inputs.varying, [[None] * len(keys) for keys in inputs.keys])
        with TorchProfileBackend.scope(Scope(Component.GRADIENT)):
            try:
                with TorchGradBackend.functional():
                    gradients, (losses, new_states) = self._gradient(
                        [value.detach() for value in values], states, without_keys
                    )
            except Exception as error:  # what torch.compile cannot compile is recorded as it runs
                if self._compiled_once:
                    raise
                self._gradient = None
                warnings.warn(
                    "torch.compile cannot compile the training step, it is recorded as it runs "
                    f"(as Compilation.REGIONS): {str(error).splitlines()[0] if str(error) else type(error).__name__}",
                    RuntimeWarning,
                    stacklevel=4,
                )
                return super()._evaluate(values, states, inputs)
            self._compiled_once = True
            for value, gradient in zip(_differentiated(values), StepFunction.averaged(list(gradients), _torch())):
                if value.grad is None:
                    value.grad = gradient.clone()
                else:
                    value.grad.copy_(gradient)
        losses = {name: loss.detach() for name, loss in losses.items()}
        return losses, [state.detach() for state in new_states], sum(losses.values())


class _Recording:
    """A recorded step: the graph, the tensors it reads (the fixed inputs
    in place, a tensor per varying input, the states), the varying inputs
    last copied in, and the tensors it writes (losses, new states, the
    summed losses). It holds the fixed inputs although it reads them in
    place: the recordings are found by their `id`, which a new tensor
    could take over once the old one is freed."""

    def __init__(self, graph, fixed, inputs, last, states, losses, new_states, total) -> None:
        self.graph, self.fixed, self.inputs, self.last, self.states = graph, fixed, inputs, last, states
        self.losses, self.new_states, self.total = losses, new_states, total


@contextlib.contextmanager
def _seeded(device: torch.device, keys: list):
    """The CUDA generator of `device` seeded from `keys` (none: as it is)
    and, on several ranks, the rank; restored afterwards."""
    if not keys:
        yield
        return
    seeds = tuple(TorchRandomBackend.seed_of(key) for key in keys)
    if TorchParallelBackend.world() > 1:
        seeds = (*seeds, TorchParallelBackend.rank())
    seed = hash(seeds) & (2**63 - 1)
    generator = torch.cuda.default_generators[device.index if device.index is not None else torch.cuda.current_device()]
    state = generator.get_state()
    generator.manual_seed(seed)
    try:
        yield
    finally:
        generator.set_state(state)


class _Reset:
    """Resets the parameters and the optimizer state to those at its
    creation, in place (new optimizer state to zeros)."""

    def __init__(self, optimizer: torch.optim.Optimizer, values: list) -> None:
        self.optimizer = optimizer
        self.values = [(v, v.detach().clone()) for v in values]
        self.state = {
            id(p): {k: t.clone() for k, t in state.items() if isinstance(t, torch.Tensor)}
            for p, state in optimizer.state.items()
        }

    def __call__(self) -> None:
        with torch.no_grad():
            for value, saved in self.values:
                value.copy_(saved)
            for p, state in self.optimizer.state.items():
                saved = self.state.get(id(p), {})
                for k, t in state.items():
                    if isinstance(t, torch.Tensor):
                        t.copy_(saved[k]) if k in saved else t.zero_()


def _torch() -> type:
    from qewton.backends.torch.base import TorchBackend

    return TorchBackend


def _average_gradients(values: list) -> None:
    """The gradients of `values` averaged over the ranks, in place
    (`StepFunction.averaged`)."""
    with_gradient = [value for value in _differentiated(values) if value.grad is not None]
    averaged = StepFunction.averaged([value.grad for value in with_gradient], _torch())
    for value, gradient in zip(with_gradient, averaged):
        if gradient is not value.grad:
            value.grad.copy_(gradient)


def _differentiated(values: list) -> list:
    """The parameter values `backward` accumulates gradients into: only
    those, not inputs prepared for derivatives (e.g. the points of a
    PINN)."""
    return [value for value in values if value.requires_grad]


def _flatten(inputs) -> list:
    """The arrays of nested lists, in order."""
    if isinstance(inputs, (list, tuple)):
        return [t for item in inputs for t in _flatten(item)]
    return [inputs]


def _unflatten(inputs, arrays):
    """`inputs` with its arrays replaced by the next of `arrays`."""
    if isinstance(inputs, (list, tuple)):
        return [_unflatten(item, arrays) for item in inputs]
    return next(arrays)


def _fused_if_possible(parameters: list, options: dict[str, Any]) -> dict[str, Any]:
    """`options` with `fused=True` if torch can fuse the update of
    `parameters` and the caller chose no implementation."""
    if "fused" in options or "foreach" in options:
        return options
    fusable = bool(parameters) and all(
        p.is_cuda and p.is_floating_point() for p in parameters
    )
    return {**options, "fused": True} if fusable else options


def _parameters_of(optimizer: torch.optim.Optimizer) -> list[torch.Tensor]:
    return [p for group in optimizer.param_groups for p in group["params"]]


def _real(value: torch.Tensor) -> torch.Tensor:
    """A complex tensor as its real view, a real one unchanged."""
    return torch.view_as_real(value) if value.is_complex() else value


def _array(value: torch.Tensor) -> np.ndarray:
    """A state tensor as NumPy array of its real view (`OptimBackend.state_of`)."""
    return _real(value.detach()).cpu().numpy().copy()


def _like(array: np.ndarray, parameter: torch.Tensor) -> torch.Tensor:
    """The real view `array` as a state tensor of `parameter`: its dtype
    (complex again for a complex parameter) and device."""
    tensor = torch.as_tensor(np.asarray(array), device=parameter.device)
    if parameter.is_complex():
        tensor = torch.view_as_complex(tensor.contiguous())
    return tensor.to(parameter.dtype)
