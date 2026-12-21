"""`PdeTypeAnalysis`: the type of each bulk equation, the kind of its nonlinearity and
the symmetry of its operator, read from the derivatives of its unknowns."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from enum import Enum

from qewton.config.variables import Variable
from qewton.problems.equations.analysis.dependencies import DependencyAnalysis
from qewton.problems.equations.analysis.kinds import ConstraintKind, KindAnalysis
from qewton.problems.equations.analysis.linearity import LinearityAnalysis, Split
from qewton.problems.equations.analysis.normal_forms import NormalizationAnalysis
from qewton.problems.equations.analysis.orders import OrdersAnalysis
from qewton.problems.equations.analysis.report import Analysis, Report
from qewton.problems.equations.expressions import (
    Differentiation,
    Expr,
    FunctionSymbol,
    Linearity,
    Term,
)

Path = tuple[Differentiation, ...]


@dataclass(frozen=True)
class PrincipalPart:
    """The highest derivatives of the unknowns in a bulk equation in normal form.

    The spatial part is made of the occurrences of spatial order m without time
    derivatives. Each has to act as a power of a Laplacian in one set of
    directions, as Δu, ∇·(nu ∇u), ∂_{x_1}∂_{x_1} u or Δ²u do; its symbol then has
    the sign of the coefficient of its term times (−1)^(m/2), counting functions in
    the coefficient as positive. The part is definite if every direction its
    derivatives are taken along has one sign, the same for all, and indefinite if
    the signs differ between directions, as in u_xx − u_yy.

    Args:
        time_order: The highest time order k of an unknown.
        space_order: The highest spatial order m of an unknown.
        spatial_sign: For an even m: the sign of the symbol of a definite spatial
            part, 0 for an indefinite one, None if it cannot tell.
        time_sign: For k > 0: the sign of the coefficients of the time
            derivatives of order k without spatial derivatives; None for mixed
            signs.
        scalar: Whether the unknowns of the equation are scalar.

    Attributes:
        time_order (int): k.
        space_order (int): m.
        spatial_sign (int or None): The sign of a definite spatial part, 0 if
            indefinite.
        time_sign (int or None): The sign of the time derivatives of order k.
        scalar (bool): Whether the unknowns are scalar.
        orientation (int or None): time_sign · spatial_sign: 1 with the signs of the
            heat or the wave equation, −1 with the opposite signs; None if either is
            unknown or the spatial part is indefinite.
    """

    time_order: int
    space_order: int
    spatial_sign: int | None
    time_sign: int | None
    scalar: bool

    @classmethod
    def of(
        cls,
        terms: Iterable[Term],
        unknowns: Collection[FunctionSymbol],
        time: Variable | None,
    ) -> PrincipalPart:
        """The principal part of an equation.

        Args:
            terms: The terms of the equation in normal form.
            unknowns: The unknowns of the task.
            time: The time coordinate, or None.

        Returns:
            PrincipalPart: Its principal part.
        """
        found = [
            (term.coefficient, symbol, path)
            for term in terms
            for symbol, path in term.expr.derivative_paths()
            if symbol in unknowns
        ]
        k = max((_temporal(path, time) for _, _, path in found), default=0)
        m = max((_spatial(path, time) for _, _, path in found), default=0)
        spatial = [
            (c, path)
            for c, _, path in found
            if _temporal(path, time) == 0 and _spatial(path, time) == m
        ]
        temporal = [
            c
            for c, _, path in found
            if _temporal(path, time) == k and not _spatial(path, time)
        ]
        return cls(
            time_order=k,
            space_order=m,
            spatial_sign=_spatial_sign(spatial, m) if m and m % 2 == 0 else None,
            time_sign=_sign(temporal) if k else None,
            scalar=all(symbol.shape == () for _, symbol, _ in found),
        )

    @property
    def orientation(self) -> int | None:
        if not self.spatial_sign or self.time_sign is None:
            return None
        return self.spatial_sign * self.time_sign


class PdeType(str, Enum):
    """The type of a bulk equation, from its `PrincipalPart` of time order k and
    spatial order m.

    - ELLIPTIC: k = 0, m even, a definite spatial part, as −Δu = f; or k = m = 2
      with the signs of a Laplacian in space and time, as ∂_t²u + Δu = 0.
    - PARABOLIC: k = 1, m even, a definite spatial part with the signs of the heat
      equation, as ∂_t u − Δu = f or ∂_t u + Δ²u = 0.
    - HYPERBOLIC: k = m = 2 with the signs of the wave equation; k = m = 1, as
      transport; k = 0, m = 1 for scalar unknowns, as b·∇u = f; or k = 0, m even
      and an indefinite spatial part, as u_xx − u_yy = 0.
    - DISPERSIVE: k = 1 and m odd from 3, as ∂_t u + ∂_x³ u = 0.
    - ORDINARY: k > 0, m = 0: an ordinary differential equation in time.
    - ALGEBRAIC: no derivative of an unknown.
    - OTHER: anything else, as a backward heat equation or a spatial part whose
      sign it cannot tell.
    """

    ELLIPTIC = "elliptic"
    PARABOLIC = "parabolic"
    HYPERBOLIC = "hyperbolic"
    DISPERSIVE = "dispersive"
    ORDINARY = "ordinary"
    ALGEBRAIC = "algebraic"
    OTHER = "other type"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def of(cls, principal: PrincipalPart) -> PdeType:
        """The type of an equation.

        Args:
            principal: Its principal part.

        Returns:
            PdeType: The type.
        """
        if principal.time_order == 0:
            return cls._stationary(principal)
        return cls._evolution(principal)

    @classmethod
    def _evolution(cls, principal: PrincipalPart) -> PdeType:
        # The type of an equation with time derivatives.
        k, m = principal.time_order, principal.space_order
        if m == 0:
            return cls.ORDINARY
        if k == 1 and m % 2:
            return cls.HYPERBOLIC if m == 1 else cls.DISPERSIVE
        if k == 1 and principal.orientation == 1:
            return cls.PARABOLIC
        if k == m == 2 and principal.orientation is not None:
            return cls.HYPERBOLIC if principal.orientation == 1 else cls.ELLIPTIC
        return cls.OTHER

    @classmethod
    def _stationary(cls, principal: PrincipalPart) -> PdeType:
        # The type of an equation without time derivatives.
        m = principal.space_order
        if m == 0:
            return cls.ALGEBRAIC
        if m == 1:
            return cls.HYPERBOLIC if principal.scalar else cls.OTHER
        if principal.spatial_sign is None:
            return cls.OTHER
        return cls.ELLIPTIC if principal.spatial_sign else cls.HYPERBOLIC


class Nonlinearity(str, Enum):
    """How a bulk equation depends on its unknowns, by its terms of the highest
    derivative order n.

    - LINEAR: linearly, or affinely.
    - SEMILINEAR: nonlinearly only in terms of order below n, as u³ in
      ∂_t u − Δu + u³ = 0 or u·∂_x u in the viscous Burgers equation.
    - QUASILINEAR: in terms of order n, linearly in their derivatives of order n,
      as u·∂_x u in ∂_t u + u·∂_x u = 0, or ∇·(u² ∇u).
    - FULLY_NONLINEAR: nonlinearly in derivatives of order n, as (Δu)² or
      |∇u|² in |∇u|² = 1.
    """

    LINEAR = "linear"
    SEMILINEAR = "semilinear"
    QUASILINEAR = "quasilinear"
    FULLY_NONLINEAR = "fully nonlinear"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def of(cls, split: Split, unknowns: Collection[FunctionSymbol]) -> Nonlinearity:
        """The nonlinearity of an equation.

        Args:
            split: The split of the equation.
            unknowns: The unknowns of the task.

        Returns:
            Nonlinearity: The strongest nonlinearity of its terms.
        """
        if split.linearity is not Linearity.NONLINEAR:
            return cls.LINEAR
        order = max(_order(term.expr, unknowns) for term in split.operator)
        found = [cls._of_term(term, unknowns, order) for term in split.nonlinear]
        return max(found, key=list(cls).index)

    @classmethod
    def _of_term(
        cls, term: Term, unknowns: Collection[FunctionSymbol], order: int
    ) -> Nonlinearity:
        # The nonlinearity of a nonlinear term of an equation of the given order. A
        # single factor of that order that is linear in the unknowns, or a
        # derivative of a lower-order expression, is linear in its highest
        # derivatives.
        if _order(term.expr, unknowns) < order:
            return cls.SEMILINEAR
        principal = [f for f in term.factors if _order(f, unknowns) == order]
        if len(principal) == 1:
            factor = principal[0]
            linear = factor.linearity(unknowns) is not Linearity.NONLINEAR
            if linear or factor.differentiation() is not None:
                return cls.QUASILINEAR
        return cls.FULLY_NONLINEAR


class Symmetry(str, Enum):
    """Whether the spatial operator of a bulk equation, its occurrences of unknowns
    without time derivatives, is symmetric.

    - SYMMETRIC: every occurrence is of even spatial order, of one unknown, as in
      −Δu + u or ∇·(nu ∇u).
    - NONSYMMETRIC: an occurrence is of odd spatial order, as ∇u in b·∇u.
    - OTHER: it cannot tell, as the equation is nonlinear or nonlocal, or its
      operator couples several unknowns.
    """

    SYMMETRIC = "symmetric"
    NONSYMMETRIC = "nonsymmetric"
    OTHER = "symmetry unknown"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def of(
        cls,
        split: Split,
        unknowns: Collection[FunctionSymbol],
        time: Variable | None,
        nonlocal_: bool,
    ) -> Symmetry:
        """The symmetry of the operator of an equation.

        Args:
            split: The split of the equation.
            unknowns: The unknowns of the task.
            time: The time coordinate, or None.
            nonlocal_: Whether the equation is nonlocal in an unknown.

        Returns:
            Symmetry: The symmetry.
        """
        if split.linearity is Linearity.NONLINEAR or nonlocal_:
            return cls.OTHER
        found = [
            (symbol, path)
            for term in split.operator
            for symbol, path in term.expr.derivative_paths()
            if symbol in unknowns and not _temporal(path, time)
        ]
        if len({symbol for symbol, _ in found}) > 1:
            return cls.OTHER
        if any(_spatial(path, time) % 2 for _, path in found):
            return cls.NONSYMMETRIC
        return cls.SYMMETRIC


class PdeTypeAnalysis(Analysis):
    """The `PdeType`, the `Nonlinearity` and the `Symmetry` of every bulk equation
    with an unknown.

    Attributes:
        principal (dict): Each such equation, by index, with its `PrincipalPart`.
        types (dict): Each such equation with its type.
        nonlinearity (dict): Each such equation with its nonlinearity.
        symmetry (dict): Each such equation with the symmetry of its operator.
    """

    title = "pde types"

    def __init__(self, report: Report):
        super().__init__(report)
        unknowns = self.task.unknowns
        time = self.task.problem.time
        forms = report[NormalizationAnalysis].forms
        splits = report[LinearityAnalysis].splits
        nonlocal_along = report[OrdersAnalysis].nonlocal_along
        functions = report[DependencyAnalysis].functions
        indices = [
            i
            for i in report[KindAnalysis].of_kind(ConstraintKind.BULK)
            if any(f in unknowns for f in functions[i])
        ]
        self.principal = {
            i: PrincipalPart.of(forms[i].terms, unknowns, time) for i in indices
        }
        self.types = {i: PdeType.of(self.principal[i]) for i in indices}
        self.nonlinearity = {i: Nonlinearity.of(splits[i], unknowns) for i in indices}
        self.symmetry = {
            i: Symmetry.of(splits[i], unknowns, time, bool(nonlocal_along[i]))
            for i in indices
        }

    def __str__(self) -> str:
        if not self.types:
            return "no bulk equation with an unknown"
        return "\n".join(
            f"{i + 1}. {self.types[i]}, {self.nonlinearity[i]}, {self.symmetry[i]}"
            for i in self.types
        )


def _temporal(path: Path, time: Variable | None) -> int:
    # The order of a path along time.
    return sum(step.temporal(time) for step in path)


def _spatial(path: Path, time: Variable | None) -> int:
    # The order of a path along the other coordinates.
    return sum(step.spatial(time) for step in path)


def _order(expr: Expr, unknowns: Collection[FunctionSymbol]) -> int:
    # The highest derivative order of an occurrence of an unknown in an expression.
    return max(
        (
            sum(step.order for step in path)
            for symbol, path in expr.derivative_paths()
            if symbol in unknowns
        ),
        default=0,
    )


def _sign(coefficients: Iterable[float]) -> int | None:
    # The common sign of the coefficients; None for mixed signs.
    signs = {1 if c > 0 else -1 for c in coefficients}
    return signs.pop() if len(signs) == 1 else None


def _spatial_sign(occurrences: Iterable[tuple[float, Path]], order: int) -> int | None:
    # The sign of the symbol of a spatial principal part of even order: definite
    # (±1), indefinite (0), or None if an occurrence is no power of a Laplacian in
    # one set of directions or a direction is missing or has both signs.
    signs: dict[Variable, set[int]] = {}
    along: set[Variable] = set()
    for coefficient, path in occurrences:
        groups = Counter[frozenset]()
        for step in path:
            groups[step.directions] += step.order
        if len(groups) != 1:
            return None
        sign = (1 if coefficient > 0 else -1) * (-1) ** (order // 2)
        for direction in next(iter(groups)):
            signs.setdefault(direction, set()).add(sign)
        along |= {leaf for step in path for c in step.along for leaf in c.leaves}
    if set(signs) != along or any(len(found) > 1 for found in signs.values()):
        return None
    found = {sign for values in signs.values() for sign in values}
    return found.pop() if len(found) == 1 else 0
