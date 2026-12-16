"""The weak formulation: integrals over measures, one residual per test function.

The form is written in space only (method of lines): a time-dependent problem keeps
its time derivatives inside the integrands, and the test functions depend on space.
The classes are `Printable`: their text is written by `printing/text.py`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from qewton.config.variables import Variable
from qewton.equations.diagnostics import Diagnostic
from qewton.equations.analysis import FunctionSpace
from qewton.equations.expr import Expr, FunctionSymbol, Linearity
from qewton.equations.geometry import Periodic, SetNode
from qewton.equations.model import Constraint
from qewton.equations.printable import Printable


@dataclass(frozen=True)
class Measure(Printable):
    """Where an integral is taken: `dx` over a domain, `ds` over a boundary; a part
    of a set is named, e.g. `ds(Gamma_D)`."""

    on: SetNode

    @property
    def is_boundary(self) -> bool:
        """Whether the integral is over a boundary or a part of one (`ds`)."""
        return self.on.on_boundary

    @property
    def is_part(self) -> bool:
        """Whether the integral is over a part of a set, which the measure names."""
        return self.on.whole != self.on


@dataclass(frozen=True)
class FormTerm(Printable):
    """`sign * integral of integrand over measure`, with `sign` +1 or -1."""

    sign: int
    integrand: Expr
    measure: Measure


@dataclass(frozen=True)
class Residual(Printable):
    """`F(u; v) = sum of terms`, required to vanish for every test function `v`.

    `constraint_index` is the index of the normalized constraint that was tested.
    """

    unknown: FunctionSymbol
    test: FunctionSymbol
    constraint_index: int
    terms: tuple[FormTerm, ...]


@dataclass(frozen=True)
class WeakProblem(Printable):
    """A problem in weak form.

    `tests` gives the test function of every unknown and `spaces` the space it needs
    after integration by parts. `essential` are the Dirichlet conditions, imposed on
    the space and not in the form; `periodic` are the declared periodic pairs, which
    belong to the space too. `constraints` are the conditions that stay as they are
    (initial and global ones). `diagnostics` hold what could not be compiled.
    """

    unknowns: tuple[FunctionSymbol, ...]
    tests: Mapping[FunctionSymbol, FunctionSymbol]
    spaces: Mapping[FunctionSymbol, FunctionSpace]
    residuals: tuple[Residual, ...]
    essential: tuple[Constraint, ...]
    periodic: tuple[Periodic, ...]
    constraints: tuple[Constraint, ...]
    time: Variable | None
    diagnostics: tuple[Diagnostic, ...]

    @property
    def linearity(self) -> Linearity:
        """NONLINEAR if some term is nonlinear in the unknowns, else LINEAR if some
        term contains one, else NONE."""
        unknowns = frozenset(self.unknowns)
        found = {
            term.integrand.linearity(unknowns)
            for residual in self.residuals
            for term in residual.terms
        }
        if Linearity.NONLINEAR in found:
            return Linearity.NONLINEAR
        return Linearity.LINEAR if Linearity.LINEAR in found else Linearity.NONE

    def operator_terms(self, residual: Residual) -> tuple[FormTerm, ...]:
        """The terms of `residual` that contain an unknown: the form a(u, v)."""
        return tuple(t for t in residual.terms if self._has_unknown(t))

    def source_terms(self, residual: Residual) -> tuple[FormTerm, ...]:
        """The terms without an unknown; the load is ℓ(v) = -sum of them."""
        return tuple(t for t in residual.terms if not self._has_unknown(t))

    def _has_unknown(self, term: FormTerm) -> bool:
        unknowns = frozenset(self.unknowns)
        return term.integrand.linearity(unknowns) is not Linearity.NONE
