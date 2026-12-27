"""Callbacks measuring a training: one quantity each."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from typing import Any, Literal

from qewton.analyzers.analyze import analyze
from qewton.analyzers.measurements import Measurement, MemorySplit, PeakMemory, Timing, Trace, UnitValues
from qewton.analyzers.report import Environment, ResourceReport
from qewton.backends.parallel import gathered
from qewton.constraints.base import ConstraintObjective
from qewton.graphs.nodes import Node
from qewton.optim.base import EvaluationPhase
from qewton.optim.trainer.callbacks.base_callback import Callback
from qewton.optim.trainer.training_controllers import TrainerState

#: Bytes per MiB, the unit of memory in `callback_info`.
MIB = 2**20


class MeasuringCallback(Callback):
    """A callback measuring the steps of a training with a new measurement
    per training (`new_measurement`).

    Each optimization phase is a group (column ``phase``, its index); a
    step's training losses are its values. The first step of a phase is a
    compile unit (it compiles a compiled step and builds the optimizer
    state), as is every step in which the phase's step compiled again
    (:attr:`~qewton.optim.trainer.training_controllers.OptimizationPhase.compilations`,
    e.g. for a smaller last batch). After the training, `report` holds the
    result and `callback_info` the values of :meth:`info`. In a training
    placed over several ranks every rank measures; at the end the rows of
    every rank, with a column ``rank``, form the report (on every rank,
    and the trainer that started the ranks takes it), and `callback_info`
    holds the values of the rank.

    Args:
        label: The name of the training in the report.
        priority: As for :class:`~qewton.optim.trainer.callbacks.base_callback.Callback`.
    """

    def __init__(self, label: str = "", priority: int = 0) -> None:
        super().__init__(priority)
        self.label = label
        #: The result of the last training, None before it ended.
        self.report: ResourceReport | None = None
        self._measurement: Measurement | None = None
        self._phase = -1
        self._compilations = 0
        self._first_step = True
        self._values = UnitValues()

    @abstractmethod
    def new_measurement(self) -> Measurement:
        """The measurement of one training."""

    @abstractmethod
    def info(self, measurement: Measurement) -> dict[str, Any]:
        """The values written to `callback_info` after the training, by
        name (None where not measured); the same names before it."""

    def add_callback_info_to_state(self, state: TrainerState) -> None:
        state.callback_info.update(self.info(self.new_measurement()))

    def on_training_start(self, state: TrainerState) -> None:
        self._measurement = self.new_measurement()
        self._phase = -1
        self.report = None

    def on_optimization_phases_start(self, state: TrainerState) -> None:
        self._phase += 1
        self._compilations = state.current_optimization_phase.compilations
        self._first_step = True
        self._measurement.start_group({"phase": self._phase})

    def training_step(self, phase_idx: int, state: TrainerState) -> None:
        self._measurement.unit_started()

    def on_train_step_end(self, state: TrainerState) -> None:
        compilations = state.current_optimization_phase.compilations
        compiled = self._first_step or compilations != self._compilations
        self._compilations, self._first_step = compilations, False
        # a tuple: the trainer refills the dict of losses in place
        self._values = UnitValues(tuple(state.losses[EvaluationPhase.TRAIN].values()))
        self._measurement.unit_ended(self._values, compiled)

    def on_optimization_phases_end(self, state: TrainerState) -> None:
        self._measurement.end_group(self._values)

    def on_training_end(self, state: TrainerState) -> None:
        measurement = self._measurement
        environment = Environment.of(self._values.backend, self._values.device)
        rows = _of_every_rank(measurement.rows, state)
        self.report = ResourceReport(self.label, environment, {measurement.name: rows})
        state.callback_info.update(self.info(measurement))

    def result(self) -> ResourceReport | None:
        return self.report

    def take_result(self, result: ResourceReport | None) -> None:
        self.report = result


class TrainingTimeCallback(MeasuringCallback):
    """Measures the time per training step (:class:`Timing`).

    `callback_info`: ``"Time per step [ms]"`` (median over the windows of
    all phases without compile unit), ``"Compile time [s]"``.

    Args:
        window: Steps per window (:class:`Timing`).
        label, priority: As for :class:`MeasuringCallback`.
    """

    def __init__(self, window: int = 100, label: str = "", priority: int = 0) -> None:
        super().__init__(label, priority)
        self.window = window

    def new_measurement(self) -> Timing:
        return Timing(self.window)

    def info(self, measurement: Timing) -> dict[str, Any]:
        seconds = measurement.median_seconds()
        return {
            "Time per step [ms]": None if seconds is None else seconds * 1e3,
            "Compile time [s]": measurement.compile_seconds() if measurement.rows else None,
        }


class MemoryCallback(MeasuringCallback):
    """Measures the peak device memory of each optimization phase
    (:class:`PeakMemory`).

    `callback_info`: ``"Peak memory [MiB]"`` (the highest peak of the
    phases; None where the backend does not report it).

    Args:
        label, priority: As for :class:`MeasuringCallback`.
    """

    def new_measurement(self) -> PeakMemory:
        return PeakMemory()

    def info(self, measurement: PeakMemory) -> dict[str, Any]:
        peak = measurement.highest_peak()
        return {"Peak memory [MiB]": None if peak is None else peak / MIB}


class TraceCallback(MeasuringCallback):
    """Records what ran where in a few steps of each optimization phase
    (:class:`Trace`), e.g. to see which nodes the time of a step goes to
    and whether the device waits for the host.

    `callback_info`: ``"Device busy [%]"`` (:meth:`Trace.device_busy`;
    None without kernels, e.g. on the CPU).

    Args:
        units: Steps reported per phase.
        skip: Steps of a phase before the trace starts (the first
            compiles).
        label, priority: As for :class:`MeasuringCallback`.
    """

    def __init__(self, units: int = 3, skip: int = 1, label: str = "", priority: int = 0) -> None:
        super().__init__(label, priority)
        self.units, self.skip = units, skip

    def new_measurement(self) -> Trace:
        return Trace(self.units, self.skip)

    def info(self, measurement: Trace) -> dict[str, Any]:
        busy = measurement.device_busy()
        return {"Device busy [%]": None if busy is None else busy * 100}


class MemorySplitCallback(MeasuringCallback):
    """Splits the device memory of a few steps of each optimization phase
    (:class:`MemorySplit`) into the parameters, the optimizer state, the
    data, what the nodes hold and the working memory; per node in an
    eager training (``compile=False``), else warns.

    `callback_info` (of the last reported step; None where not measured,
    e.g. on the CPU): ``"Parameters [MiB]"``, ``"Optimizer state [MiB]"``
    (of the last phase, :meth:`~qewton.backends.optim.OptimBackend.state_size`),
    ``"Data [MiB]"``, ``"Held by nodes [MiB]"``, ``"Working memory [MiB]"``.

    Args:
        units: Steps reported per phase.
        skip: Steps of a phase before the recording starts (the first
            compiles and builds the optimizer state).
        label, priority: As for :class:`MeasuringCallback`.
    """

    def __init__(self, units: int = 1, skip: int = 1, label: str = "", priority: int = 0) -> None:
        super().__init__(label, priority)
        self.units, self.skip = units, skip

    def new_measurement(self) -> MemorySplit:
        return MemorySplit(self.units, self.skip)

    def on_optimization_phases_end(self, state: TrainerState) -> None:
        phase = state.current_optimization_phase
        backend = phase.backend
        self._measurement.resident(
            sum(backend.memory_consumption(value) for value in phase.parameters.values()),
            backend.optim.state_size(phase.optimizer_obj),
        )
        super().on_optimization_phases_end(state)

    def info(self, measurement: MemorySplit) -> dict[str, Any]:
        split = measurement.split()
        last = split[-1] if split else {}
        mib = lambda key: None if last.get(key) is None else last[key] / MIB  # noqa: E731
        return {
            "Parameters [MiB]": mib("parameters"),
            "Optimizer state [MiB]": mib("optimizer_state"),
            "Data [MiB]": mib("data"),
            "Held by nodes [MiB]": mib("nodes"),
            "Working memory [MiB]": mib("working"),
        }


class ModelParameterSizeCallback(Callback):
    """Writes the size of the parameters of nodes to `callback_info` at
    the start of the training, as ``"Parameter size [MB]"`` (or KB, GB),
    to be minimized in a tuning.

    Args:
        parameter_nodes: The nodes whose parameters are counted.
        memory_format: The unit of the size.
        priority: As for :class:`~qewton.optim.trainer.callbacks.base_callback.Callback`.
    """

    def __init__(
        self,
        parameter_nodes: list[Node],
        memory_format: Literal["KB", "MB", "GB"] = "MB",
        priority: int = 0,
    ) -> None:
        self.parameter_nodes = parameter_nodes
        self.memory_key = f"Parameter size [{memory_format}]"
        self.memory_scale = 1024 ** {"KB": 1, "MB": 2, "GB": 3}[memory_format]
        super().__init__(priority)

    def add_callback_info_to_state(self, state: TrainerState) -> None:
        state.callback_info[self.memory_key] = 0
        state.callback_objectives[self.memory_key] = ConstraintObjective.MINIMIZE

    def on_training_start(self, state: TrainerState) -> None:
        total_size = sum(
            node.backend.memory_consumption(value)
            for node in self.parameter_nodes
            for value in node.trainable_parameters.values()
        )
        state.callback_info[self.memory_key] = round(total_size / self.memory_scale, 2)


class EvaluationTimeCallback(Callback):
    """Measures the time of a function after the training, e.g. an
    evaluation of the trained model, with :func:`analyze` and
    :class:`Timing`.

    `callback_info`: ``"Evaluation time [ms]"`` (median per call).

    Args:
        f: The function, called without arguments, returning the values it
            computes (see :func:`analyze`), e.g.
            ``lambda: graph.run(compiled=True)``.
        units: Measured calls.
        warmup: Calls before them.
        window: Calls per window (:class:`Timing`); 1 measures the time of
            one call alone.
        label: The name of the run in the report.
        priority: As for :class:`~qewton.optim.trainer.callbacks.base_callback.Callback`.
    """

    #: The name of the value in `callback_info`.
    key = "Evaluation time [ms]"

    def __init__(
        self,
        f: Callable[[], Any],
        units: int = 10,
        warmup: int = 1,
        window: int = 1,
        label: str = "",
        priority: int = 0,
    ) -> None:
        super().__init__(priority)
        self.f, self.units, self.warmup, self.window, self.label = f, units, warmup, window, label
        #: The result of the last measurement, None before it.
        self.report: ResourceReport | None = None

    def add_callback_info_to_state(self, state: TrainerState) -> None:
        state.callback_info[self.key] = None

    def on_training_end(self, state: TrainerState) -> None:
        timing = Timing(self.window)
        report = analyze(self.f, [timing], warmup=self.warmup, units=self.units, label=self.label)
        tables = {name: _of_every_rank(rows, state) for name, rows in report.tables.items()}
        self.report = ResourceReport(report.label, report.environment, tables, report.accuracy)
        seconds = timing.median_seconds()
        state.callback_info[self.key] = None if seconds is None else seconds * 1e3

    def result(self) -> ResourceReport | None:
        return self.report

    def take_result(self, result: ResourceReport | None) -> None:
        self.report = result


def _of_every_rank(rows: list[dict], state: TrainerState) -> list[dict]:
    """`rows` of every rank of a training placed over several ranks, each
    with its ``rank`` first; `rows` themselves on one rank."""
    backend = state.backend
    if backend is None or backend.parallel.world() == 1:
        return rows
    return [{"rank": rank, **row} for rank, ranks_rows in enumerate(gathered(backend, rows)) for row in ranks_rows]
