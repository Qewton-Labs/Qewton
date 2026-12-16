"""learn: a task that learns a mapping from data, with or without equations.

    task = eq.learn(inputs={f: f_samples, g: g_samples}, outputs={u: u_samples})
    print(eq.AnalysisContext(task).report())

It is an ordinary `Task`. The inputs vary from sample to sample, so each sample is
one instance of a batch: all inputs share one batch axis, `sample`, since the i-th
sample is the i-th entry of each of them. The outputs are unknowns whose samples are
observed, and `Task.mapping` records that they depend on the inputs. The samples are
the `FunctionData` of the functions (`Task.data`), and can be set later with
`task.set_data`; other functions of a problem get theirs through `fixed=`.
Without a problem the task has no equations, and the analysis looks at the data
alone; a problem adds the physics that is known, and the training becomes hybrid
where data and equations meet.

The samples may be anything `Samples.of` reads: tensors of any backend, lists of
them, or sequences that load lazily, so data larger than memory works as well. The
analysis reads only their shapes and sizes (see `analysis/layouts.py`); `on` ties
the samples of a function to a set, whose geometry says where their values sit:

    Omega = eq.domain(mesh_geometry)
    task = eq.learn(inputs={f: fs}, outputs={u: us}, on={f: Omega, u: Omega})

A sample is read in the order of its function's inputs, the output components last.
Data stored in another order says which axis holds what by a `DataConfiguration`,
whose geometries also place the values (see `model/axes.py`):

    config = DataConfiguration(BatchAxes(None), GeometryAxes(times), GeometryAxes(mesh))
    task = eq.learn(inputs={f: fs}, outputs={u: eq.FunctionData(us, config=config)})
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace

from qewton.equations.expr import FunctionSymbol
from qewton.equations.geometry import SetNode
from qewton.equations.model.data import FunctionData
from qewton.equations.model.problem import Problem
from qewton.equations.model.builder import TaskBuilder, entries_of
from qewton.equations.model.roles import Role, TaskError
from qewton.equations.model.task import LearnedMapping, Task


def learn(
    inputs: Mapping[FunctionSymbol, object] | Iterable[FunctionSymbol],
    outputs: Mapping[FunctionSymbol, object] | Iterable[FunctionSymbol],
    problem: Problem | None = None,
    on: Mapping[FunctionSymbol, SetNode] | None = None,
    noisy: bool = False,
    fixed: object = None,
) -> Task:
    """The task of learning the mapping from `inputs` to `outputs`.

    Args:
        inputs: The functions the mapping takes: a list, or a dict from each to its
            data: a `FunctionData`, or samples it wraps (anything `Samples.of`
            reads, one sample per entry of the first axis; None for none yet).
        outputs: The functions it gives, as a list or a dict from each to its data.
        problem: The equations that are known, if any. Inputs and outputs that are
            not in it are added to it as functions without equations.
        on: The set the samples of a function lie on, for inputs and outputs given
            without a `FunctionData`: its geometry says where their values sit, and
            for an output a set smaller than where it lives (e.g. a boundary) means
            it is observed there only. By default, everywhere.
        noisy: Whether the output samples carry measurement noise, for outputs given
            without a `FunctionData`.
        fixed: Data of the other functions and sets of `problem`, as for
            `Problem.task`.

    Raises:
        TypeError: for keys that are not functions or `on` values that are not
            sets.
        TaskError: for no output, a function that is both an input and an output,
            different numbers of samples, data that cannot be read or does not fit
            its function, or a set outside the function's inputs.
    """
    given = _functions(inputs, "inputs")
    wanted = _functions(outputs, "outputs")
    if on is not None and not isinstance(on, Mapping):
        raise TypeError("`on` must be a dict from functions to sets.")
    on = dict(on or {})
    if on.keys() - given.keys() - wanted.keys():
        raise TaskError("`on` names a set for the inputs and outputs only.")
    mapping = LearnedMapping(tuple(given), tuple(wanted))

    functions = tuple(dict.fromkeys((*given, *wanted)))
    if problem is None:
        problem = Problem((), functions=functions)
    else:
        extra = tuple(f for f in functions if f not in problem.symbols())
        if extra:
            problem = replace(problem, functions=problem.functions + extra)
    builder = TaskBuilder(problem)
    # Every output is observed: its data, or where it will come from.
    builder.add(
        Role.UNKNOWN,
        {f: _data(value, on.get(f), noisy) for f, value in wanted.items()},
    )
    builder.add(
        Role.VARYING,
        {
            f: _data(value, on.get(f), False) if value is not None or f in on else None
            for f, value in given.items()
        },
    )
    builder.add(Role.FIXED, fixed)
    return builder.build(mapping)


def _data(value: object, on: SetNode | None, noisy: bool) -> FunctionData:
    """`value` as FunctionData; `on` and `noisy` apply to a plain value."""
    if isinstance(value, FunctionData):
        return value
    return FunctionData(value, on=on, noisy=noisy)


def _functions(entries: object, what: str) -> dict[FunctionSymbol, object]:
    """{function: data or None} from a dict, or from a list of functions."""
    found = entries_of(entries, what)
    for function in found:
        if not isinstance(function, FunctionSymbol):
            raise TypeError(
                f"`{what}` needs functions as keys, got {type(function).__name__}."
            )
    return found
