import matplotlib

matplotlib.use("Agg")

from qewton.equations import (
    Column,
    DiagramNode,
    TimeVariable,
    Domain,
    Eq,
    FunctionSymbol,
    Problem,
    Slice,
    Variable,
    coupling_diagram,
    dt,
    lap,
    plot_coupling,
)
from qewton.equations.fixtures import heat, stokes
from qewton.equations.model import Role


def _named(problem, name):
    return next(s for s in problem.symbols() if s.variable.name == name)


def test_stokes_diagram_has_data_sets_unknowns_and_coordinates():
    problem = stokes()
    task = problem.task(unknown=[_named(problem, "u"), _named(problem, "p")])
    diagram = coupling_diagram(task)

    assert diagram.labels(Column.EQUATIONS) == ("c1", "c2")
    assert diagram.labels(Column.UNKNOWNS) == ("p[0]", "u[0]", "u[1]")
    assert diagram.roles[DiagramNode(Column.DATA, _named(problem, "f"))] is Role.FIXED
    assert diagram.columns[Column.SETS]
    assert diagram.columns[Column.COORDINATES]
    assert {e.kind for e in diagram.edges} >= {
        "occurs",
        "posed",
        "contains",
        "on",
        "in",
    }
    assert sum(e.matched for e in diagram.edges) >= 3


def test_heat_diagram_marks_varying_data_and_can_be_drawn():
    problem = heat()
    task = problem.task(unknown=[_named(problem, "w")])
    diagram = coupling_diagram(task)

    assert "t" in diagram.labels(Column.COORDINATES)
    assert plot_coupling(task) is not None


def test_data_and_unknowns_are_linked_to_every_set_they_are_evaluated_on():
    x, t = Variable("x", dim=2), TimeVariable()
    u = FunctionSymbol(Variable("u", dim=1), x * t)
    f = FunctionSymbol(Variable("f", dim=1), t)
    omega, interval = Domain("Omega", ambient=x), Domain("I", ambient=t)
    bulk, start = omega * interval, omega * Slice(t, 0.0)
    problem = Problem((Eq(dt(u, t) - lap(u, x), f).on(bulk), Eq(u, 0).on(start)))
    diagram = coupling_diagram(problem.task(unknown=[u], fixed=[f]))
    on = {(e.left.label, e.right.label) for e in diagram.edges if e.kind == "on"}
    assert ("u[0]", str(start)) in on and ("u[0]", str(bulk)) in on
    assert ("f", str(bulk)) in on


def test_nodes_hold_what_they_stand_for():
    x = Variable("x", dim=1)
    u = FunctionSymbol(Variable("u", dim=1), x)
    f, g = (FunctionSymbol(Variable("f", dim=1), x) for _ in range(2))
    omega = Domain("Omega", ambient=x)
    problem = Problem((Eq(-lap(u, x), f + g).on(omega),))
    diagram = coupling_diagram(problem.task(unknown=[u], fixed=[f, g]))
    data = diagram.columns[Column.DATA]
    assert {node.item for node in data} == {f, g}
    assert diagram.labels(Column.DATA) == ("f", "f")
    (equation,) = diagram.columns[Column.EQUATIONS]
    assert equation.item == 0 and equation.label == "c1"
