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
where data and equations meet. The samples are carried along in `Task.mapping`;
reading them, and checking them against the functions and their sets, comes later.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace

from qewton.config.variables import Variable
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.geometry.sets import SetNode
from qewton.equations.model.observation import Observed
from qewton.equations.model.problem import Problem
from qewton.equations.model.task import LearnedMapping, Task, TaskError


def _functions(entries: object, what: str) -> dict[FunctionSymbol, object]:
    """{function: samples or None} from a dict, or from a list of functions."""
    if isinstance(entries, Mapping):
        found = dict(entries)
    elif isinstance(entries, Iterable) and not isinstance(entries, (str, bytes)):
        found = {function: None for function in entries}
    else:
        raise TypeError(f"`{what}` must be a list of functions or a dict of samples.")
    for function in found:
        if not isinstance(function, FunctionSymbol):
            raise TypeError(
                f"`{what}` needs functions as keys, got {type(function).__name__}."
            )
    return found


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
            samples, one entry per sample along the first axis.
        outputs: The functions it gives, as a list or a dict from each to its
            samples.
        problem: The equations that are known, if any. Inputs and outputs that are
            not in it are added to it as functions without equations.
        on: For outputs sampled on part of where they live, the set their samples
            lie on (e.g. a boundary); by default, everywhere.
        noisy: Whether the output samples carry measurement noise.
    """
    given = _functions(inputs, "inputs")
    wanted = _functions(outputs, "outputs")
    if not wanted:
        raise ValueError("A mapping needs at least one output.")
    both = sorted(str(f.variable.name) for f in given.keys() & wanted.keys())
    if both:
        raise TaskError(f"{', '.join(both)} cannot be both an input and an output.")
    on = dict(on or {})
    if on.keys() - wanted.keys():
        raise TaskError("`on` names a set for outputs only.")

    functions = tuple(dict.fromkeys((*given, *wanted)))
    if problem is None:
        problem = Problem((), functions=functions)
    else:
        known = problem.symbols()
        extra = tuple(f for f in functions if f not in known)
        if extra:
            problem = replace(problem, functions=problem.functions + extra)
    observed = {output: Observed(on=on.get(output), noisy=noisy) for output in wanted}
    task = problem.task(unknown=list(wanted), varying=list(given), observed=observed)
    samples = {f: v for f, v in {**given, **wanted}.items() if v is not None}
    axis = _sample_axis(problem)
    return replace(
        task,
        batch_axes={**task.batch_axes, **{f: axis for f in given}},
        mapping=LearnedMapping(tuple(given), tuple(wanted), samples),
    )


def _sample_axis(problem: Problem) -> Variable:
    """The batch axis of the samples, named so that it clashes with no coordinate."""
    taken = {str(axis.name) for axis in problem.coordinates()}
    name = "sample"
    while name in taken:
        name += "_"
    return Variable(name, dim=1)
