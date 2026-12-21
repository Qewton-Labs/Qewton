"""Tasks: roles and data of the functions of a problem."""

# pylint: disable=invalid-name  # names mirror the notation: Omega, I
import numpy as np
import pytest

from qewton.config.axes import BatchAxes
from qewton.config.errors import DataConfigMismatchError
from qewton.config.variables import TimeVariable, Variable
from qewton.geometries import GridGeometry, Interval
from qewton.problems.equations import (
    ArrayData,
    Coord,
    DomainData,
    Eq,
    ExpressionData,
    FunctionSymbol,
    Problem,
    Task,
    d,
    domain,
    lap,
    sin,
)
from qewton.problems.equations.tests.meshes import unit_square

x = Variable("x", dim=2)
t = TimeVariable()
mesh = unit_square(x, name="Omega")
times = GridGeometry(t, np.linspace(0.0, 1.0, 10)[:, None], name="I")
Omega, I = domain(mesh), domain(times)

u = FunctionSymbol(Variable("u", dim=1), x * t)
f = FunctionSymbol(Variable("f", dim=1), x * t)
nu = FunctionSymbol(Variable("nu", dim=1), None)
a = FunctionSymbol(Variable("a", dim=1), None)
heat = Problem([Eq(d(u, t) - nu * lap(u, x), f, on=Omega * I)], functions=[a])


def batched(count: int, batch: BatchAxes) -> ArrayData:
    """Data of f on Omega × I with `count` instances."""
    return ArrayData(np.zeros((count, 4, 10, 1)), batch=batch, on=Omega * I)


class TestRoles:
    def test_every_function_is_unknown_or_given(self):
        task = heat.task(unknowns=[u], given={f: 0.0, nu: 0.1, a: 1.0})
        assert task.unknowns == (u,)
        assert isinstance(task.given[nu], ExpressionData)
        assert Task(heat, (u,), {f: 0.0, nu: 0.1, a: 1.0}).unknowns == task.unknowns

    @pytest.mark.parametrize(
        "unknowns, given, observed, message",
        [
            ([u], {f: 0.0, nu: 0.1}, {}, "a is neither unknown nor given"),
            ([u, f], {f: 0.0, nu: 0.1, a: 1.0}, {}, "f is listed more than once"),
            (
                [u],
                {f: 0.0, nu: 0.1, a: 1.0, u.__class__(Variable("g", dim=1), None): 0.0},
                {},
                "g is not in the problem",
            ),
            ([u], {f: 0.0, nu: 0.1, a: 1.0}, {f: 0.0}, "f is given, but observations"),
        ],
    )
    def test_roles_that_do_not_fit_the_problem_are_refused(
        self, unknowns, given, observed, message
    ):
        with pytest.raises(ValueError, match=message):
            heat.task(unknowns=unknowns, given=given, observed=observed)

    def test_entries_are_functions_and_data(self):
        with pytest.raises(TypeError, match="Expected a function in unknowns"):
            heat.task(unknowns=["u"], given={f: 0.0, nu: 0.1, a: 1.0})
        with pytest.raises(TypeError, match="Cannot use a set as data"):
            heat.task(unknowns=[u], given={f: set(), nu: 0.1, a: 1.0})
        with pytest.raises(TypeError, match="Expected a Problem"):
            Task("heat", (u,))

    def test_data_may_come_later(self):
        task = heat.task(unknowns=[u], given={f: None, nu: 0.1, a: None})
        assert task.missing == (f, a)
        assert task.given[f] is None and str(task.given[nu]) == "0.1"


class TestReference:
    def test_an_unknown_has_observations_and_a_reference(self):
        B = BatchAxes(None)
        observed = ArrayData(np.zeros((5, 4, 10, 1)), batch=B, on=Omega * I, noisy=True)
        reference = ArrayData(np.zeros((5, 4, 10, 1)), batch=B, on=Omega * I)
        task = heat.task(
            unknowns=[u],
            given={f: batched(5, B), nu: 0.1, a: 1.0},
            observed={u: observed},
            reference={u: reference},
        )
        assert task.observed[u] is observed and task.reference[u] is reference
        assert task.layouts[observed] is not task.layouts[reference]

    def test_a_reference_is_of_an_unknown(self):
        with pytest.raises(
            ValueError, match="f is given, but references are of unknowns"
        ):
            heat.task(unknowns=[u], given={f: 0.0, nu: 0.1, a: 1.0}, reference={f: 0.0})

    def test_a_reference_is_computed_from_given_functions(self):
        B = BatchAxes(None)
        exact = ExpressionData(a * sin(Coord(x, 0)))
        given = {
            f: ExpressionData(a * sin(Coord(x, 0))),
            nu: 0.1,
            a: DomainData(Interval(a.variable, 0.0, 1.0), batch=B),
        }
        task = heat.task(unknowns=[u], given=given, reference={u: exact})
        assert task.batch_axes_of(exact) == (B,)
        with pytest.raises(ValueError, match="computed from u, which is not a given"):
            heat.task(unknowns=[u], given=given, reference={u: ExpressionData(2 * u)})

    def test_array_data_belongs_to_one_function(self):
        data = ArrayData(np.zeros((4, 10, 1)), on=Omega * I)
        given = {f: data, nu: 0.1, a: 1.0}
        with pytest.raises(ValueError, match="array data of f is given for u too"):
            heat.task(unknowns=[u], given=given, reference={u: data})


class TestInstances:
    def test_observations_vary_as_their_unknown(self):
        B = BatchAxes(None)
        given = {f: batched(5, B), nu: 0.1, a: 1.0}
        with pytest.raises(
            ValueError,
            match=r"u varies along the batch axes of the data of f \(5 instances\), "
            "but its observations do not",
        ):
            heat.task(unknowns=[u], given=given, observed={u: np.zeros((4, 10, 1))})

    def test_observations_with_batch_axes_of_their_own_are_refused(self):
        given = {f: batched(5, BatchAxes(None)), nu: 0.1, a: 1.0}
        observed = {u: batched(5, BatchAxes(None))}
        with pytest.raises(
            ValueError,
            match=r"The observations of u vary along batch axes no other data has \(5 "
            r"instances\) instead of the batch axes of the data of f \(5 instances\), "
            "which u varies along. Data of the same instances shares one BatchAxes",
        ):
            heat.task(unknowns=[u], given=given, observed=observed)

    def test_observations_vary_only_as_their_unknown(self):
        B = BatchAxes(None)
        given = {f: batched(5, B), nu: 0.1, a: 1.0}
        observed = {u: ArrayData(np.zeros((5, 3, 4, 10, 1)), batch=(B, BatchAxes(3)))}
        with pytest.raises(
            ValueError,
            match=r"The observations of u vary along batch axes no other data has \(3 "
            r"instances\), but u does not: u varies only along the batch axes of the "
            r"data of f \(5 instances\)\.",
        ):
            heat.task(unknowns=[u], given=given, observed=observed)

    def test_a_reference_varies_only_with_the_data_of_its_unknown(self):
        B = BatchAxes(None)
        given = {f: 0.0, nu: 0.1, a: DomainData(Interval(a.variable, 0.0, 1.0), batch=B)}
        with pytest.raises(
            ValueError,
            match=r"The reference of u varies along the batch axes of the data of a "
            r"\(instances open\), but u does not: u depends on nu, f, whose data has "
            "no batch axes",
        ):
            heat.task(unknowns=[u], given=given, reference={u: a * sin(Coord(x, 0))})

    def test_observations_may_vary_with_data_to_come(self):
        observed = {u: batched(5, BatchAxes(None))}
        task = heat.task(
            unknowns=[u], given={f: None, nu: 0.1, a: 1.0}, observed=observed
        )
        assert task.missing == (f,)


class TestDependencies:
    def test_data_varies_along_the_batch_axes_of_what_it_is_computed_from(self):
        B = BatchAxes(None)
        given = {
            f: ExpressionData(a * sin(Coord(x, 0))),
            nu: 0.1,
            a: DomainData(Interval(a.variable, 0.0, 1.0), batch=B),
        }
        task = heat.task(unknowns=[u], given=given)
        assert task.batch_axes_of(given[f]) == (B,)
        assert not task.batch_axes_of(task.given[nu])
        assert task.instances.batch_axes == (B,)

    def test_data_is_computed_from_given_functions(self):
        with pytest.raises(ValueError, match="computed from u, which is not a given"):
            heat.task(unknowns=[u], given={f: 2 * u, nu: 0.1, a: 1.0})

    def test_data_is_not_computed_in_a_cycle(self):
        with pytest.raises(ValueError, match="cycle: nu → a → nu"):
            heat.task(unknowns=[u], given={f: 0.0, nu: 2 * a, a: 3 * nu})


class TestBinding:
    def test_arrays_are_laid_out_and_count_their_instances(self):
        B = BatchAxes(None)
        observed = ArrayData(
            [np.zeros((4, 10, 1))] * 5, batch=B, on=Omega * I, noisy=True
        )
        task = heat.task(
            unknowns=[u],
            given={f: batched(5, B), nu: 0.1, a: 1.0},
            observed={u: observed},
        )
        assert [layout.function for layout in task.layouts.values()] == [f, u]
        assert task.instances.count(B) == 5
        assert task.batch_axes_of(observed) == (B,)

    def test_data_on_one_batch_axes_has_as_many_instances(self):
        B = BatchAxes(None)
        given = {f: batched(5, B), nu: ArrayData(np.zeros((6, 1)), batch=B), a: 1.0}
        with pytest.raises(DataConfigMismatchError, match="5 .*the data of f.* 6"):
            heat.task(unknowns=[u], given=given)

    def test_separate_batch_axes_have_their_own_instances(self):
        Bf, Bnu = BatchAxes(None), BatchAxes(None)
        given = {f: batched(5, Bf), nu: ArrayData(np.zeros((6, 1)), batch=Bnu), a: 1.0}
        task = heat.task(unknowns=[u], given=given)
        assert task.instances.count(Bf) == 5 and task.instances.count(Bnu) == 6

    def test_a_batch_axes_serves_several_tasks(self):
        B = BatchAxes(None)
        for count in (5, 8):
            task = heat.task(unknowns=[u], given={f: batched(count, B), nu: 0.1, a: 1.0})
            assert task.instances.count(B) == count
        assert B.shape[0].size is None

    def test_data_that_does_not_fit_its_function_is_refused(self):
        with pytest.raises(ValueError, match="The data of f has shape"):
            heat.task(unknowns=[u], given={f: np.zeros((4, 3)), nu: 0.1, a: 1.0})


def test_the_task_reads_as_a_list():
    B = BatchAxes(None)
    given = {
        f: batched(5, B),
        nu: DomainData(Interval(nu.variable, 0.1, 1.0), batch=B),
        a: None,
    }
    observed = {u: ArrayData(np.zeros((5, 4, 10, 1)), batch=B, on=Omega * I, noisy=True)}
    reference = {u: nu * sin(Coord(x, 0))}
    task = heat.task(unknowns=[u], given=given, observed=observed, reference=reference)
    assert str(task) == "\n".join(
        [
            "unknowns: u",
            "given:",
            "  f: an array of shape (5, 4, 10, 1) on Omega × I, axes [batch: 5, x: 4, "
            "t: 10, components: 1]",
            "  nu: drawn from Interval",
            "  a: data to come",
            "observed:",
            "  u: an array of shape (5, 4, 10, 1) on Omega × I, noisy, axes [batch: 5, "
            "x: 4, t: 10, components: 1]",
            "reference:",
            "  u: nu·sin(x_1)",
            "batch axes: 5 instances",
        ]
    )
