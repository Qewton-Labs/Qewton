"""signatures: what each function is, as a type checker would show it.

For every function of a problem: the coordinates it depends on (its declared inputs),
its batch axis if it varies, its output shape, and the sets it is evaluated on.

    u : x → ℝ        on Omega, Gamma_D, Gamma_N
    nu : P → ℝ       varying, constant in x

Inputs are declared, never inferred. The analysis adds only what it can know:
the shape (see `infer_shapes`), the sets, and a warning for an input
that no constraint makes use of.

`inherited_batch` lists the batch axes an unknown takes from varying data it couples
to (u depends on a varying nu, so u has a value per instance too); they come from
the structure analysis (see `build_inherited_batch_axes`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass


from qewton.config.variables import Variable
from qewton.equations.diagnostics import Diagnostic, warning
from qewton.equations.analysis.prepare.infer import Inference
from qewton.equations.expr.base import Expr
from qewton.equations.expr.leaves import FunctionSymbol
from qewton.equations.expr.ops import Shape
from qewton.equations.expr.wrappers import Integral, Restrict
from qewton.equations.geometry.coordinates import coordinate_factors
from qewton.equations.geometry.sets import Product, SetNode, factors, is_subset
from qewton.equations.model.problem import Problem
from qewton.equations.model.task import Role, Task


@dataclass(frozen=True)
class Signature:
    """One function's type.

    `axes` are the declared input coordinates in order, `batch` is the parameter axis
    of a varying function (or None), and `inherited_batch` lists axes propagated to an
    unknown through coupled constraints. `shape` is the output shape, `evaluated_on`
    the sets the function is evaluated on, none of them inside another, and `role`
    comes from the task. `shape_assumed` is True when the shape was not declared and
    had to be taken as scalar.
    """

    symbol: FunctionSymbol
    axes: tuple[Variable, ...]
    batch: Variable | None
    shape: Shape
    evaluated_on: tuple[SetNode, ...]
    role: Role
    shape_assumed: bool = False
    inherited_batch: tuple[Variable, ...] = ()

    @property
    def bulk(self) -> tuple[SetNode, ...]:
        """The sets of lowest codimension the function is evaluated on, where it
        lives in full; () if it is evaluated nowhere (no equation uses it)."""
        if not self.evaluated_on:
            return ()
        lowest = self.evaluated_on[0].codim
        return tuple(s for s in self.evaluated_on if s.codim == lowest)

    def __str__(self) -> str:
        inputs = [str(a.name) for a in self.axes]
        if self.batch is not None:
            inputs.append(str(self.batch.name))
        inputs.extend(str(axis.name) for axis in self.inherited_batch)
        domain = " × ".join(inputs) if inputs else "·"
        shape = f"ℝ^{self.shape}" if self.shape else "ℝ"
        assumed = " (assumed)" if self.shape_assumed else ""
        inherited = (
            f"; inherits {', '.join(str(a.name) for a in self.inherited_batch)}"
            if self.inherited_batch
            else ""
        )
        sets = ", ".join(str(s) for s in self.evaluated_on)
        where = f"  on {sets}" if sets else ""
        return (
            f"{self.symbol.variable.name} : {domain} → {shape}{assumed}"
            f"  [{self.role.value}{inherited}]{where}"
        )


@dataclass(frozen=True)
class Signatures:
    """The signature of every function, and what the analysis noticed on the way."""

    table: dict[FunctionSymbol, Signature]
    diagnostics: tuple[Diagnostic, ...]

    def __getitem__(self, symbol: FunctionSymbol) -> Signature:
        return self.table[symbol]

    def __iter__(self) -> Iterator[Signature]:
        return iter(self.table.values())

    def __str__(self) -> str:
        return "\n".join(str(signature) for signature in self)


def _narrowed(where: SetNode | None, on: SetNode) -> SetNode:
    """The set a restriction evaluates on, inside a constraint holding on `where`.

    A restriction to a boundary inside a constraint lifted to boundary x I still
    evaluates on boundary x I: the factors it does not mention are kept.
    """
    if not isinstance(where, Product) or not on.axes < where.axes:
        return on
    rest = tuple(f for f in where.factors if not f.axes & on.axes)
    return Product((on,) + rest) if rest else on


def _integrated(where: SetNode | None, over: SetNode) -> SetNode:
    """The set an integrand over `over` is evaluated on, in a constraint on `where`."""
    if where is None:
        return over
    rest = tuple(f for f in factors(where) if not f.axes & over.axes)
    return Product((over,) + rest) if rest else over


def _occurrences(expr: Expr, where: SetNode | None):
    """Yield (function, set it is evaluated on) for every function in `expr`.

    A restriction or an integral changes the set; everything else keeps it.
    """
    if isinstance(expr, FunctionSymbol):
        yield expr, where
    elif isinstance(expr, Restrict):
        yield from _occurrences(expr.expr, _narrowed(where, expr.on))
    elif isinstance(expr, Integral):
        # The integrand varies over the integration set and, through the other
        # coordinates, over the set the constraint holds on: K(x, y) in the
        # integral over y of a constraint on x is evaluated on x times y.
        yield from _occurrences(expr.expr, _integrated(where, expr.over))
    else:
        for child in expr.children():
            yield from _occurrences(child, where)


def _outermost(sets: set[SetNode]) -> tuple[SetNode, ...]:
    kept = [s for s in sets if not any(o != s and is_subset(s, o) for o in sets)]
    return tuple(sorted(kept, key=lambda s: (s.codim, str(s))))


def evaluation_sets(problem: Problem) -> dict[FunctionSymbol, set[SetNode]]:
    """Every set each function is evaluated on, including sets inside larger ones."""
    evaluated: dict[FunctionSymbol, set[SetNode]] = {}
    for constraint in problem.constraints:
        for side in constraint.sides:
            for symbol, where in _occurrences(side, constraint.on):
                if where is not None:
                    evaluated.setdefault(symbol, set()).add(where)
    return evaluated


def build_signatures(
    task: Task,
    problem: Problem,
    inference: Inference,
    inherited: Mapping[FunctionSymbol, tuple[Variable, ...]],
) -> Signatures:
    """The signature of every function of the task's problem.

    `problem` is the normalized problem, so time lifting is already applied: a
    condition on a boundary for a time-dependent function counts as evaluated on
    boundary × I. `inference` holds its shapes and `inherited` the batch axes that
    unknowns inherit (see `build_inherited_batch_axes`).
    """

    evaluated = evaluation_sets(problem)
    seen_with = {
        s: frozenset().union(*(w.axes for w in sets)) for s, sets in evaluated.items()
    }

    table: dict[FunctionSymbol, Signature] = {}
    found: list[Diagnostic] = []
    for symbol in sorted(inference.shapes, key=lambda s: str(s.variable.name)):
        axes = () if symbol.inputs is None else coordinate_factors(symbol.inputs)
        table[symbol] = Signature(
            symbol,
            axes,
            task.batch_axes.get(symbol),
            inference.shapes[symbol],
            _outermost(evaluated.get(symbol, set())),
            task.roles[symbol],
            symbol in inference.defaulted,
            inherited.get(symbol, ()),
        )
        if symbol in evaluated:
            unused = [a for a in axes if a.whole not in seen_with[symbol]]
            if unused:
                names = ", ".join(str(a.name) for a in unused)
                found.append(
                    warning(
                        f"{symbol.variable.name} is declared to depend on {names}, "
                        "but no constraint it appears in holds on a set with it. "
                        "Drop the input, or hold the constraint on a larger set.",
                        symbol,
                    )
                )
    return Signatures(table, tuple(found))
