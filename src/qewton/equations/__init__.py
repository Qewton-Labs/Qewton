"""Symbolic PDE problems: geometry, expressions, constraints, analysis and weak forms.

    import qewton.equations as eq

    x = eq.Variable("x", dim=2)
    Omega = eq.Domain("Omega", ambient=x)
    u = eq.FunctionSymbol(eq.Variable("u", dim=1), x)
    wall = eq.Boundary(Omega)
    problem = eq.Problem(
        (
            eq.Eq(-eq.lap(u, x), 1).on(Omega),
            eq.Eq(eq.Restrict(u, wall), 0).on(wall),
        )
    )

    ctx = eq.AnalysisContext(problem.task(unknown=[u]))
    print(ctx.report())

A time-dependent problem uses a `TimeVariable` (one-dimensional, named "t"); the
problem finds it among its coordinates:

    t = eq.TimeVariable()
    w = eq.FunctionSymbol(eq.Variable("w", dim=1), x * t)

Sets can also come from geometries, named like them; the markers of a mesh name the
parts of its boundary:

    Omega = eq.domain(mesh_geometry)               # or eq.domain(circle, "Omega")
    inlet, wall, outlet = eq.boundary_parts(Omega)

A mapping can also be learned from data, without equations or next to known ones:

    task = eq.learn(inputs={f: f_samples, g: g_samples}, outputs={u: u_samples})

The samples may be numpy arrays, torch tensors, lists of them, or sequences that
load lazily (`eq.Samples`); the analysis reads only their shapes and sizes. Data of
any function is a `FunctionData` (values, where they lie, whether they are noisy,
and a `DataConfiguration` saying which axis holds what if they are not in the order
of the function's inputs), and can also be given later:

    task = problem.task(unknown=[u], varying=[nu])
    task.set_data(nu, eq.FunctionData(nu_samples, noisy=True))

Each varying function has a batch axis; those whose configurations start with the
same `BatchAxes` object share one, and observations of an unknown that depends on
several vary along each, one per combination (see `model/batches.py`).

The package is layered; each layer builds only on the ones before it, and its
`__init__.py` lists its public names, which are all available from here:

    geometry   the sets constraints hold on
    expr       expressions and the operator registry
    model      constraints, Problem and Task
    analysis   AnalysisContext and everything it finds out
    compile    the weak form
    printing   readable text and the coupling diagram
"""

# The layers list their public names in their own __all__.
# pylint: disable=wildcard-import,unused-wildcard-import,redefined-builtin
from qewton.config.variables import Variable
from qewton.equations import analysis, compile, expr, geometry, model, printing
from qewton.equations.analysis import *
from qewton.equations.compile import *
from qewton.equations.diagnostics import Diagnostic, Severity
from qewton.equations.expr import *
from qewton.equations.geometry import *
from qewton.equations.model import *
from qewton.equations.printing import *

__all__ = ["Variable", "Diagnostic", "Severity"]
__all__ += geometry.__all__
__all__ += expr.__all__
__all__ += model.__all__
__all__ += analysis.__all__
__all__ += compile.__all__
__all__ += printing.__all__
