"""The signature of an unknown, and its check of a model."""

# pylint: disable=missing-function-docstring
from __future__ import annotations

import pytest

from qewton.algorithms import FCN
from qewton.config.variables import Variable
from qewton.problems.equations import FunctionSymbol
from qewton.problems.formulations import Signature
from qewton.problems.formulations.tests.fields import q, t, u, x


def fcn(inputs: Variable, output: Variable) -> FCN:
    return FCN(in_neurons=inputs, hidden_neurons=4, out_neurons=output, n_hidden_layers=1)


class TestSignature:
    def test_inputs_and_output(self):
        signature = Signature(u)
        assert signature.inputs == (x,)
        assert signature.output == u.variable
        assert str(signature) == "(x) -> u"

    def test_the_inputs_of_a_product_are_its_coordinates_in_order(self):
        assert Signature(q).inputs == (x, t)

    def test_a_constant_has_no_signature(self):
        with pytest.raises(ValueError, match="constant"):
            Signature(FunctionSymbol(Variable("c", dim=1), None))


class TestCheck:
    @pytest.mark.parametrize(
        "unknown, inputs", [(u, x), (q, x * t)], ids=["u(x)", "q(x, t)"]
    )
    def test_a_fitting_model_passes(self, unknown, inputs):
        Signature(unknown).check(fcn(inputs, unknown.variable))

    def test_a_model_with_other_inputs_is_refused_with_the_inputs_to_take(self):
        with pytest.raises(ValueError, match=r"in_neurons=x \* t"):
            Signature(q).check(fcn(x, q.variable))

    def test_a_model_with_another_output_is_refused_with_the_output_to_return(self):
        with pytest.raises(ValueError, match="out_neurons=u"):
            Signature(u).check(fcn(x, Variable("w", dim=1)))
