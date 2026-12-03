"""learn: a task that learns a mapping from data, with or without equations.

    task = eq.learn(inputs={f: f_samples, g: g_samples}, outputs={u: u_samples})
    print(eq.AnalysisContext(task).report())

It is an ordinary `Task`. The inputs vary from sample to sample, so each sample is
one instance of a batch: all inputs share one batch axis, `sample`, since the i-th
sample is the i-th entry of each of them. The outputs are unknowns whose samples are
observed, and `Task.mapping` records that they depend on the inputs, together with
the samples given.
Without a problem the task has no equations, and the analysis looks at the data
alone; a problem adds the physics that is known, and the training becomes hybrid
where data and equations meet.

The samples may be anything `Samples.of` reads: tensors of any backend, lists of
them, or sequences that load lazily, so data larger than memory works as well. The
analysis reads only their shapes and sizes (see `analysis/layouts.py`); `on` ties
the samples of a function to a set, whose geometry says where their values sit:

    Omega = eq.domain(mesh_geometry)
    task = eq.learn(inputs={f: fs}, outputs={u: us}, on={f: Omega, u: Omega})
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace

from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.geometry.sets import SetNode
from qewton.equations.model.observation import Observed
from qewton.equations.model.problem import Problem
from qewton.equations.model.samples import Samples
from qewton.equations.model.task import (
    LearnedMapping,
    Role,
    Task,
    TaskBuilder,
    entries_of,
)


def learn(
    inputs: Mapping[FunctionSymbol, object] | Iterable[FunctionSymbol],
    outputs: Mapping[FunctionSymbol, object] | Iterable[FunctionSymbol],
    problem: Problem | None = None,
    on: Mapping[FunctionSymbol, SetNode] | None = None,
    noisy: bool = False,
) -> Task:
    """The task of learning the mapping from `inputs` to `outputs`.

    Args:
        inputs: The functions the mapping takes: a list, or a dict from each to its
            samples (anything `Samples.of` reads, one sample per entry of the first
            axis; None for a function without data).
        outputs: The functions it gives, as a list or a dict from each to its
            samples.
        problem: The equations that are known, if any. Inputs and outputs that are
            not in it are added to it as functions without equations.
        on: The set the samples of a function lie on, for inputs and outputs: its
            geometry says where their values sit, and for an output a set smaller
            than where it lives (e.g. a boundary) means it is observed there only.
            By default, everywhere, at points not known.
        noisy: Whether the output samples carry measurement noise.

    Raises:
        TypeError: for keys that are not functions, `on` values that are not sets,
            or data `Samples.of` cannot read.
        TaskError: for no output, a function that is both an input and an output,
            different numbers of samples, an `on` key outside the mapping, or a set
            outside the function's inputs.
    """
    given = _functions(inputs, "inputs")
    wanted = _functions(outputs, "outputs")
    if on is not None and not isinstance(on, Mapping):
        raise TypeError("`on` must be a dict from functions to sets.")
    on = dict(on or {})
    data = {f: Samples.of(v) for f, v in {**given, **wanted}.items() if v is not None}
    mapping = LearnedMapping(tuple(given), tuple(wanted), data, on)

    functions = tuple(dict.fromkeys((*given, *wanted)))
    if problem is None:
        problem = Problem((), functions=functions)
    else:
        extra = tuple(f for f in functions if f not in problem.symbols())
        if extra:
            problem = replace(problem, functions=problem.functions + extra)
    builder = TaskBuilder(problem)
    builder.add(Role.UNKNOWN, list(wanted))
    builder.add(Role.VARYING, list(given))
    observed = {output: Observed(on=on.get(output), noisy=noisy) for output in wanted}
    return builder.build(observed, mapping)


def _functions(entries: object, what: str) -> dict[FunctionSymbol, object]:
    """{function: samples or None} from a dict, or from a list of functions."""
    found = entries_of(entries, what)
    for function in found:
        if not isinstance(function, FunctionSymbol):
            raise TypeError(
                f"`{what}` needs functions as keys, got {type(function).__name__}."
            )
    return found
