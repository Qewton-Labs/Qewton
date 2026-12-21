"""`Residual`: one equation of a task as a function of values at points."""

from __future__ import annotations

import inspect
import keyword
from collections.abc import Mapping
from typing import Any, ClassVar

from qewton.config.variables import Variable
from qewton.problems.equations import (
    Constraint,
    Equality,
    Expr,
    FunctionSymbol,
    Normal,
    Relation,
    SetNode,
)
from qewton.problems.formulations.pointwise.lowering import Evaluation, NodeLowering


class Residual:
    """One equation as a function of values at points: lhs − rhs, with given
    functions replaced by their expressions, computed at the points of the set it
    holds on.

    Called with the values of its inputs in the order of `inputs`, it returns the
    residual at the points of the values, computed on traced values by the
    lowerings (see `NodeLowering`). Its signature names each input after its
    Variable and annotates it with the Variable, so
    :class:`~qewton.constraints.pinn_constraint.PINNConstraint` builds one port per
    input, which :class:`~qewton.graphs.pipelines.pinn_pipeline.PINNPipeline`
    connects to the samplers and models by name.

    Args:
        constraint: The equation.
        given: The expression of each given function to replace; every other
            function, such as an unknown, is an input. None replaces none.

    Attributes:
        constraint (Constraint): The equation.
        holds_on (SetNode): The set its points lie on.
        expr (Expr): lhs − rhs, with the given functions replaced.
        inputs (tuple of Variable): The inputs, in the order they first appear in
            `expr`: functions, coordinates and `normals`.
        uses_normals (bool): Whether it reads the normals of a boundary sampler.
        relations (tuple of type): The relations it computes.
        __name__ (str): The name of the constraint, or its text.
        __signature__ (inspect.Signature): One parameter per input, named after its
            Variable and annotated with it.

    Raises:
        ValueError: For a constraint that is no equation, holds on no set or has no
            function left after the given ones are replaced, two functions with one
            Variable, an input whose name is no Python name or is shared by two
            inputs, or a node that is not computed at the points of the set.
    """

    relations: ClassVar[tuple[type[Relation], ...]] = (Equality,)

    def __init__(
        self, constraint: Constraint, given: Mapping[FunctionSymbol, Expr] | None = None
    ):
        self._check(constraint)
        self.constraint = constraint
        self.expr = self._replaced(constraint.lhs - constraint.rhs, given or {})
        if not self.expr.symbols():
            raise ValueError(
                f"{constraint} has no function left once the given ones are replaced; "
                "a residual needs an unknown."
            )
        self._check_functions()
        self.inputs = self._inputs()
        parameters = [self._parameter(variable) for variable in self.inputs]
        self.__signature__ = inspect.Signature(parameters)
        self.__annotations__ = {p.name: p.annotation for p in parameters}
        self.__name__ = constraint.name or str(constraint)

    @property
    def holds_on(self) -> SetNode:
        return self.constraint.holds_on

    @property
    def uses_normals(self) -> bool:
        return any(isinstance(node, Normal) for node in self.expr.walk())

    def __call__(self, *values: Any) -> Any:
        """The residual at the points of `values`.

        Args:
            *values: The value of each input, in the order of `inputs`.

        Returns:
            The residual: a traced value of the shape of the equation, with the
            batch axes first.

        Raises:
            TypeError: For the wrong number of values.
        """
        if len(values) != len(self.inputs):
            names = ", ".join(str(v.name) for v in self.inputs)
            raise TypeError(f"{self.__name__} takes {names}; got {len(values)} values.")
        return Evaluation(dict(zip(self.inputs, values))).of(self.expr)

    def __str__(self) -> str:
        """The residual and its set, e.g. "Δ_x u - f on Omega"."""
        return f"{self.expr} on {self.holds_on}"

    def _check(self, constraint: Constraint) -> None:
        # The constraint is an equation on a set.
        if not isinstance(constraint.relation, self.relations):
            raise ValueError(
                f"{constraint}: residuals at points are computed for equations; "
                "inequalities and complementarity get penalty residuals later."
            )
        if constraint.holds_on is None:
            raise ValueError(
                f"{constraint} holds globally, not at the points of a set; a weak "
                "formulation takes it."
            )

    @staticmethod
    def _replaced(expr: Expr, given: Mapping[FunctionSymbol, Expr]) -> Expr:
        # `expr` with every given function replaced by its expression, whose own
        # given functions are replaced too.
        def rewrite(node: Expr) -> Expr:
            if isinstance(node, FunctionSymbol) and node in given:
                return Residual._replaced(given[node], given)
            return node

        return expr.transform(rewrite)

    def _check_functions(self) -> None:
        # Each function reads the input of its Variable, so two functions need two
        # Variables.
        functions = self.expr.symbols()
        for i, function in enumerate(functions):
            for other in functions[i + 1 :]:
                if other.variable == function.variable:
                    raise ValueError(
                        f"{function} and {other} in {self.constraint} share the "
                        f"Variable {function.variable.name!r}; give them different "
                        "Variables."
                    )

    def _inputs(self) -> tuple[Variable, ...]:
        # The inputs the nodes read, in the order they first appear; reading them
        # checks that every node is computed at the points of the set.
        found: list[Variable] = []
        for node in self.expr.walk():
            for variable in NodeLowering.of(node).inputs(node, self.holds_on):
                if variable not in found:
                    found.append(variable)
        return tuple(found)

    def _parameter(self, variable: Variable) -> inspect.Parameter:
        # The parameter of the signature that takes `variable`.
        name = str(variable.name)
        if not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(
                f"The input {name!r} of {self.__class__.__name__} for "
                f"{self.constraint} is no Python name; name its Variable with one, "
                "e.g. Variable('u', dim=1)."
            )
        if sum(str(other.name) == name for other in self.inputs) > 1:
            raise ValueError(
                f"Two inputs of the residual of {self.constraint} are named {name!r}; "
                "give their Variables different names."
            )
        return inspect.Parameter(
            name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=variable
        )
