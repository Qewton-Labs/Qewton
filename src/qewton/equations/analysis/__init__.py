"""Analysis of a task: checks, structure and classification.

`AnalysisContext(task)` (`context.py`) runs the passes on demand and keeps each
result. The passes are plain functions, grouped by what they find out:

- `prepare/`: validation, normalization, shape inference, signatures;
- `structure/`: derivative orders, operator/source split, coupling graph, batching;
- `classification/`: equation and block types, condition kinds, function spaces;
- `layouts.py`: how the samples of a learning task are laid out;
- `training.py`: how each unknown can be learned;
- `problem_overview.py`: what a problem holds, before any task.

Which methods fit a task is decided by `qewton.problems.fingerprint`, on the tasks
of `qewton.problems.equations`.
"""

# Each subpackage lists its public names in its own __all__.
# pylint: disable=wildcard-import,unused-wildcard-import
from qewton.equations.analysis import classification, prepare, structure
from qewton.equations.analysis.classification import *
from qewton.equations.analysis.context import AnalysisContext, Section
from qewton.equations.analysis.prepare import *
from qewton.equations.analysis.layouts import (
    SampleLayoutReader,
    SampleLayouts,
    SampleSides,
)
from qewton.equations.analysis.problem_overview import Overview, overview
from qewton.equations.analysis.structure import *
from qewton.equations.analysis.training import TrainingMode

__all__ = [
    "AnalysisContext",
    "Section",
    "Overview",
    "overview",
    "TrainingMode",
    "SampleLayouts",
    "SampleSides",
    "SampleLayoutReader",
]
__all__ += prepare.__all__
__all__ += structure.__all__
__all__ += classification.__all__
