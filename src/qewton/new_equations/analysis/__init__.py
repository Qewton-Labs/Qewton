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
  axes of observations and references when the task is built;
- `coverage.py`: `CoverageAnalysis`, the constraints each unknown lacks (`Gap`) by
  the registered `Requirement` classes;
- `determination.py`: `DeterminationAnalysis`, how the task determines each unknown
  (`Determined`);
- `task_kind.py`: `TaskKindAnalysis`, the `Direction` and the `BatchKind` of the
  task;
- `pde_type.py`: `PdeTypeAnalysis`, the `PdeType`, the `Nonlinearity` and the
  `Symmetry` of each bulk equation, from its `PrincipalPart`.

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
from qewton.new_equations.analysis.coverage import (
    BoundaryRequirement,
    BulkRequirement,
    CoverageAnalysis,
    Gap,
    InitialRequirement,
    InterfaceRequirement,
    Requirement,
)
from qewton.new_equations.analysis.determination import (
    DeterminationAnalysis,
    Determined,
)
from qewton.new_equations.analysis.task_kind import (
    BatchKind,
    Direction,
    TaskKindAnalysis,
)
from qewton.new_equations.analysis.pde_type import (
    Nonlinearity,
    PdeType,
    PdeTypeAnalysis,
    PrincipalPart,
    Symmetry,
)

__all__ = [
    "Analysis",
    "BatchKind",
    "BatchMode",
    "BatchingAnalysis",
    "BoundaryRequirement",
    "BulkRequirement",
    "ConstraintKind",
    "CoverageAnalysis",
    "DependencyAnalysis",
    "DeterminationAnalysis",
    "Determined",
    "Direction",
    "Gap",
    "InitialRequirement",
    "InterfaceRequirement",
    "KindAnalysis",
    "LinearityAnalysis",
    "Nonlinearity",
    "NormalizationAnalysis",
    "OrdersAnalysis",
    "PdeType",
    "PdeTypeAnalysis",
    "Placement",
    "PrincipalPart",
    "Report",
    "Requirement",
    "Split",
    "Symmetry",
    "TaskKindAnalysis",
]
