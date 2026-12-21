"""Expression layer: functions, coordinates, constants and the operators on them.

- `base.py`: `Expr`, the base class; each node class answers for its own structure,
  shape, coordinates, linearity, derivatives, expansion and text;
- `leaves.py`: functions, coordinates, constants, normals and tangents;
- `operators.py`: the operators, one class per kind, and their registry `OPS`;
  calling an operator builds its expression, e.g. `grad(u, x)`;
- `apply.py`: `Apply`, an operator applied to its operands;
- `wrappers.py`: restriction, integral, mean, jump, shift and component of an
  expression;
- `terms.py`: `TermSum`, an expression as a sum of terms in one form however it is
  written;
- `linearity.py`, `derivatives.py`: how an expression depends on functions, and how
  often they are differentiated;
- `notation.py`: precedence and numbers in the text of expressions;
- `errors.py`: `ShapeError` and `AxisError`, raised when an expression is built.
"""

from qewton.problems.equations.expressions.apply import Apply
from qewton.problems.equations.expressions.base import Expr
from qewton.problems.equations.expressions.derivatives import (
    DerivativeOrders,
    Differentiation,
)
from qewton.problems.equations.expressions.errors import AxisError, ShapeError
from qewton.problems.equations.expressions.leaves import (
    Const,
    Coord,
    FrameVector,
    FunctionSymbol,
    Leaf,
    Normal,
    Tangent,
    as_expr,
)
from qewton.problems.equations.expressions.linearity import Linearity, OpLinearity
from qewton.problems.equations.expressions.notation import Precedence
from qewton.problems.equations.expressions.operators import (
    OPS,
    Derivative,
    Operator,
    OperatorRegistry,
    ScalarFunction,
    cos,
    cross,
    curl,
    d,
    div,
    dot,
    exp,
    grad,
    inner,
    lap,
    sin,
    sym,
    tangential,
    tr,
    transpose,
)
from qewton.problems.equations.expressions.terms import Term, TermSum
from qewton.problems.equations.expressions.wrappers import (
    Index,
    Integral,
    Jump,
    Mean,
    Restrict,
    Shift,
    Wrapper,
)

__all__ = [
    "Apply",
    "AxisError",
    "Const",
    "Coord",
    "Derivative",
    "DerivativeOrders",
    "Differentiation",
    "Expr",
    "FrameVector",
    "FunctionSymbol",
    "Index",
    "Integral",
    "Jump",
    "Leaf",
    "Linearity",
    "Mean",
    "Normal",
    "OPS",
    "OpLinearity",
    "Operator",
    "OperatorRegistry",
    "Precedence",
    "Restrict",
    "ScalarFunction",
    "ShapeError",
    "Shift",
    "Tangent",
    "Term",
    "TermSum",
    "Wrapper",
    "as_expr",
    "cos",
    "cross",
    "curl",
    "d",
    "div",
    "dot",
    "exp",
    "grad",
    "inner",
    "lap",
    "sin",
    "sym",
    "tangential",
    "tr",
    "transpose",
]
