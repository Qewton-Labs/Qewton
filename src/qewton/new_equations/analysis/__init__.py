"""Analysis layer: what can be told about a task from its equations and data.

- `report.py`: `Analysis`, the registered family of analyses, and `Report`, which
  computes each of them once for a task;
- `normal_forms.py`: `NormalizationAnalysis`, the constraints in normal form;
- `kinds.py`: `KindAnalysis`, bulk equations and conditions (`ConstraintKind`), and
  the relations;
- `linearity.py`: `LinearityAnalysis`, how the constraints depend on the unknowns
  (`Split`), and the coefficients of the operator;
- `orders.py`: `OrdersAnalysis`, the derivative orders of the unknowns and the
  nonlocal terms;
- `dependencies.py`: `DependencyAnalysis`, which bulk equations determine which
  unknowns, what each unknown depends on, and the blocks of unknowns that depend
  on each other;
- `batching.py`: `BatchingAnalysis`, what varies along each batch axes and how a
  varying given function enters (`Placement`, `BatchMode`); it checks the batch
  axes of observations and references when the task is built.

The report lists the analyses in the order they are registered, which is the order
of these imports.
"""

from qewton.new_equations.analysis.report import Analysis, Report
from qewton.new_equations.analysis.normal_forms import NormalizationAnalysis
from qewton.new_equations.analysis.kinds import ConstraintKind, KindAnalysis
from qewton.new_equations.analysis.linearity import LinearityAnalysis, Split
from qewton.new_equations.analysis.orders import OrdersAnalysis
from qewton.new_equations.analysis.dependencies import DependencyAnalysis
from qewton.new_equations.analysis.batching import (
    BatchingAnalysis,
    BatchMode,
    Placement,
)

__all__ = [
    "Analysis",
    "BatchMode",
    "BatchingAnalysis",
    "ConstraintKind",
    "DependencyAnalysis",
    "KindAnalysis",
    "LinearityAnalysis",
    "NormalizationAnalysis",
    "OrdersAnalysis",
    "Placement",
    "Report",
    "Split",
]
