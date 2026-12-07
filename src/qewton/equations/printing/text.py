"""Readable text for expressions, sets, constraints, problems and weak forms.

    pretty(-div(nu * grad(u, x), x))  gives  "−∇_x·(nu·∇_x u)"

`TextPrinter` holds the notation: one method per node or set class, and tables for
the operators. Operators are printed by precedence, so parentheses appear only where
they are needed. `pretty` is the printer used by `str()` on every symbolic object.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import singledispatchmethod
from typing import ClassVar

from qewton.config.variables import Variable
from qewton.equations.expr import (
    Apply,
    Expr,
    Const,
    Coord,
    FunctionSymbol,
    Normal,
    Tangent,
    OPS,
    Operator,
    Index,
    Integral,
    Restrict,
    Shift,
)
from qewton.equations.geometry import (
    Boundary,
    Domain,
    Interface,
    Part,
    Partition,
    Periodic,
    Product,
    SetNode,
    Slice,
)
from qewton.equations.compile import FormTerm, Measure, Residual, WeakProblem
from qewton.equations.model import Constraint, PendingConstraint, Relation, Problem
from qewton.equations.printable import Printable

# Precedence levels, loosest binding first.
ADD, MUL, NEG, POW, ATOM = 1, 2, 3, 4, 5

_SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_SUPERSCRIPT = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
_MINUS = "−"


class TextPrinter:
    """Prints symbolic objects as one-line text with mathematical notation.

    `print(obj)` takes an expression, a coordinate, a set, a constraint (also one
    without a set yet), a partition, a periodic declaration, a problem, or a part of
    a weak form (a measure, a term, a residual or the weak problem), and raises
    TypeError for anything else. Operators in `prefix` are written before their
    operand (∇_x u, Δ_x u); `d` is written as a quotient (∂u/∂t); other operators
    without a rule print as `name(arguments)`.
    """

    relations: ClassVar[dict[Relation, str]] = {
        Relation.EQ: "=",
        Relation.LE: "≤",
        Relation.GE: "≥",
        Relation.COMPLEMENTARITY: "⊥",
    }
    # Derivatives written before their operand, as (symbol, separator).
    prefix: ClassVar[dict[Operator, tuple[str, str]]] = {
        OPS.grad: ("∇", " "),
        OPS.div: ("∇", "·"),
        OPS.curl: ("∇", "×"),
        OPS.lap: ("Δ", " "),
    }
    precedence: ClassVar[dict[Operator, int]] = {
        OPS.add: ADD,
        OPS.sub: ADD,
        OPS.mul: MUL,
        OPS.d: MUL,  # a quotient
        OPS.pow: POW,
        OPS.neg: NEG,
        **dict.fromkeys(prefix, NEG),
    }

    @singledispatchmethod
    def print(self, obj: object) -> str:
        """The text of `obj`."""
        raise TypeError(f"Nothing to print for {type(obj).__name__}.")

    # region Expressions
    @print.register(Expr)
    @print.register(Variable)
    def _print_expr(self, expr: Expr | Variable) -> str:
        return self.node(expr)

    @singledispatchmethod
    def node(self, expr: object) -> str:
        """The text of one expression node."""
        raise TypeError(f"Nothing to print for {type(expr).__name__}.")

    @node.register
    def _variable(self, var: Variable) -> str:
        return str(var.name)

    @node.register
    def _function(self, expr: FunctionSymbol) -> str:
        return expr.name

    @node.register
    def _coord(self, expr: Coord) -> str:
        var = expr.variable
        if var.dim == 1:
            return str(var.name)
        return str(var.name) + str(expr.component + 1).translate(_SUBSCRIPT)

    @node.register
    def _const(self, expr: Const) -> str:
        return self.value(expr.value)

    @node.register
    def _normal(self, expr: Normal) -> str:
        return f"n_{{{self.set(expr.of)}}}"

    @node.register
    def _tangent(self, expr: Tangent) -> str:
        return f"τ_{{{self.set(expr.of)}}}"

    @node.register
    def _restricted(self, expr: Restrict) -> str:
        return f"{self.operand(expr.expr, ATOM)}|_{{{self.set(expr.on)}}}"

    @node.register
    def _integral(self, expr: Integral) -> str:
        return f"∫_{{{self.set(expr.over)}}} {self.operand(expr.expr, ATOM)}"

    @node.register
    def _shift(self, expr: Shift) -> str:
        name, offset = expr.axis.name, expr.offset
        if isinstance(offset, Const) and offset.is_negative:
            moved = f"{name} {_MINUS} {self.value(-offset.value)}"  # type: ignore
        else:
            moved = f"{name} + {self.operand(offset, ADD + 1)}"
        return f"{self.operand(expr.expr, ATOM)}({moved})"

    @node.register
    def _indexed(self, expr: Index) -> str:
        """`A[0, 1]` for a chain of indices, `u[0]` for one."""
        indices = []
        inner: Expr = expr
        while isinstance(inner, Index):
            indices.append(str(inner.index))
            inner = inner.expr
        return f"{self.operand(inner, ATOM)}[{', '.join(reversed(indices))}]"

    @node.register
    def _apply(self, expr: Apply) -> str:
        op, args = expr.op, expr.args
        written = self.written.get(op)
        if written is not None:
            return written(self, *args)
        if op in self.prefix:
            symbol, separator = self.prefix[op]
            operand, axes = args
            return f"{symbol}_{axes.name}{separator}{self.operand(operand, ATOM)}"
        return f"{op.name}({', '.join(self.node(arg) for arg in args)})"

    def _sum(self, first: Expr, second: Expr) -> str:
        return f"{self.operand(first, ADD)} + {self.right(second, ADD + 1)}"

    def _difference(self, first: Expr, second: Expr) -> str:
        return f"{self.operand(first, ADD)} {_MINUS} {self.right(second, ADD + 1)}"

    def _negation(self, operand: Expr) -> str:
        return f"{_MINUS}{self.operand(operand, NEG)}"

    def _partial(self, operand: Expr, axis: Variable) -> str:
        return f"∂{self.operand(operand, ATOM)}/∂{axis.name}"

    def _product(self, first: Expr, second: Expr) -> str:
        if self._reciprocal(second):
            base = second.args[0]  # type: ignore[attr-defined]
            return f"{self.operand(first, MUL)} / {self.operand(base, MUL + 1)}"
        # A quotient ∂u/∂t on the right of a product reads as one factor.
        minimum = MUL if self._quotient(second) else MUL + 1
        return f"{self.operand(first, MUL)}·{self.right(second, minimum)}"

    def _power(self, base: Expr, exponent: Expr) -> str:
        base_text = self.operand(base, ATOM)
        if isinstance(exponent, Const) and isinstance(exponent.value, int):
            return base_text + str(exponent.value).translate(_SUPERSCRIPT)
        return f"{base_text}^{self.operand(exponent, ATOM)}"

    # Operators with their own notation, and the method that writes them.
    written: ClassVar[dict[Operator, Callable[..., str]]] = {
        OPS.add: _sum,
        OPS.sub: _difference,
        OPS.neg: _negation,
        OPS.mul: _product,
        OPS.pow: _power,
        OPS.d: _partial,
    }

    def operand(self, expr: Expr, minimum: int) -> str:
        """`expr` in parentheses if it binds looser than the level `minimum`."""
        text = self.node(expr)
        return f"({text})" if self.level(expr) < minimum else text

    def right(self, expr: Expr, minimum: int) -> str:
        """The right operand of +, − or ·: also in parentheses if it starts with a
        minus sign, so that u·(−2) and u − (−v) stay readable."""
        text = self.operand(expr, minimum)
        if self._signed(expr) and self.level(expr) >= minimum:
            return f"({text})"  # not bracketed by `operand`, but starts with a minus
        return text

    def level(self, expr: Expr) -> int:
        """The precedence level of `expr` (see ADD ... ATOM)."""
        if isinstance(expr, Const) and expr.is_negative:
            return NEG
        if not isinstance(expr, Apply):
            return ATOM
        return self.precedence.get(expr.op, ATOM)

    def _signed(self, expr: Expr) -> bool:
        if isinstance(expr, Const):
            return expr.is_negative
        return isinstance(expr, Apply) and expr.op is OPS.neg

    @staticmethod
    def _quotient(expr: Expr) -> bool:
        return isinstance(expr, Apply) and expr.op is OPS.d

    @staticmethod
    def _reciprocal(expr: Expr) -> bool:
        return (
            isinstance(expr, Apply) and expr.op is OPS.pow and expr.args[1] == Const(-1)
        )

    def value(self, value: float | tuple) -> str:
        """A number, or nested tuples of numbers as a vector (…) or matrix […]."""
        if not isinstance(value, tuple):
            return f"{value:g}".replace("-", _MINUS)
        inner = ", ".join(self.value(item) for item in value)
        return f"[{inner}]" if value and isinstance(value[0], tuple) else f"({inner})"

    # endregion

    # region Sets
    @print.register(SetNode)
    def _print_set(self, node: SetNode) -> str:
        return self.set(node)

    @singledispatchmethod
    def set(self, node: object) -> str:
        """The text of a set."""
        raise TypeError(f"Nothing to print for {type(node).__name__}.")

    @set.register(Domain)
    @set.register(Part)
    def _named(self, node: Domain | Part) -> str:
        return node.name

    @singledispatchmethod
    def operand_set(self, node: SetNode) -> str:
        """The text of a set as the operand of ∂: in parentheses unless named."""
        return f"({self.set(node)})"

    @operand_set.register(Domain)
    @operand_set.register(Part)
    def _named_operand(self, node: Domain | Part) -> str:
        return self.set(node)

    @set.register
    def _boundary(self, node: Boundary) -> str:
        return f"∂{self.operand_set(node.of)}"

    @set.register
    def _interface(self, node: Interface) -> str:
        return f"{self.set(node.first)} | {self.set(node.second)}"

    @set.register
    def _product_set(self, node: Product) -> str:
        return " × ".join(self.set(f) for f in node.factors)

    @set.register
    def _slice(self, node: Slice) -> str:
        return f"{{{node.axis.name} = {self.value(node.value)}}}"

    # endregion

    # region Constraints and problems
    def relation(self, lhs: Expr, rel: Relation, rhs: Expr) -> str:
        """`lhs rel rhs`, e.g. "−Δ_x u = f"."""
        return f"{self.node(lhs)} {self.relations[rel]} {self.node(rhs)}"

    @print.register
    def _constraint(self, constraint: Constraint) -> str:
        label = f"{constraint.name}: " if constraint.name else ""
        where = "globally" if constraint.on is None else f"on {self.set(constraint.on)}"
        relation = self.relation(constraint.lhs, constraint.rel, constraint.rhs)
        return f"{label}{relation} {where}"

    @print.register
    def _pending(self, pending: PendingConstraint) -> str:
        return f"{self.relation(pending.lhs, pending.rel, pending.rhs)}  (no set yet)"

    @print.register
    def _partition(self, partition: Partition) -> str:
        parts = " ⊔ ".join(self.set(part) for part in partition.parts)
        return f"{self.set(partition.whole)} = {parts}"

    @print.register
    def _periodic(self, periodic: Periodic) -> str:
        return (
            f"{self.set(periodic.second)} = {self.set(periodic.first)} + "
            f"{self.value(periodic.offset)} along {periodic.axis.name}"
        )

    @print.register
    def _problem(self, problem: Problem) -> str:
        lines = ["constraints:" if problem.constraints else "constraints: none"]
        lines += [
            f"  {number}. {self.print(constraint)}"
            for number, constraint in enumerate(problem.constraints, start=1)
        ]
        if problem.functions:
            names = ", ".join(f.name for f in problem.functions)
            lines.append(f"functions without equations: {names}")
        sections = (
            ("partitions", problem.partitions),
            ("periodic", problem.periodic),
            ("interfaces", problem.interfaces),
        )
        for title, entries in sections:
            if entries:
                lines.append(f"{title}:")
                lines += [f"  {self.print(entry)}" for entry in entries]
        if problem.time is not None:
            lines.append(f"time: {problem.time.name}")
        return "\n".join(lines)

    # endregion

    # region Weak forms
    @print.register
    def _measure(self, measure: Measure) -> str:
        symbol = "ds" if measure.is_boundary else "dx"
        return f"{symbol}({measure.on.label})" if measure.is_part else symbol

    @print.register
    def _form_term(self, term: FormTerm) -> str:
        sign = "+" if term.sign > 0 else "-"
        return f"{sign} ∫ {self.node(term.integrand)} {self.print(term.measure)}"

    @print.register
    def _residual(self, residual: Residual) -> str:
        body = " ".join(self.print(term) for term in residual.terms) or "0"
        return f"F[{self.node(residual.test)}] = {body} = 0"

    @print.register
    def _weak_problem(self, weak: WeakProblem) -> str:
        lines = [f"find {', '.join(self.node(u) for u in weak.unknowns)}:"]
        lines += [f"  {self.print(residual)}" for residual in weak.residuals]
        lines += [f"  essential: {self.print(c)}" for c in weak.essential]
        lines += [f"  also: {self.print(c)}" for c in weak.constraints]
        lines += [
            f"  {self.node(unknown)} in {space.value}"
            for unknown, space in weak.spaces.items()
        ]
        lines += [f"  {diagnostic}" for diagnostic in weak.diagnostics]
        return "\n".join(lines)

    # endregion


_PRINTER = TextPrinter()


def pretty(obj: object) -> str:
    """Readable text for an expression, set, constraint, partition, problem or weak
    form."""
    return _PRINTER.print(obj)


Printable.printer = staticmethod(pretty)
