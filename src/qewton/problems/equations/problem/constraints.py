"""Constraints: a relation between two expressions, holding on a set.

A relation builds its constraint when called, as an operator builds its expression:

    Eq(-div(nu * grad(u, x), x), f, on=Omega)
    Eq(u, g).on(Gamma_D * I)

A constraint without a set holds globally, once, e.g. Eq(Integral(p, Omega), 0).
Each relation knows the normal form of its constraints (see `normalization.py`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

from qewton.config.variables import Variable
from qewton.problems.equations.expressions import (
    AxisError,
    Expr,
    FunctionSymbol,
    ShapeError,
    TermSum,
    as_expr,
)
from qewton.problems.equations.geometry import SetNode, check_set, coordinates_text


class Relation(ABC):
    """How the sides of a constraint relate, e.g. lhs = rhs.

    Calling a relation builds its constraint (see `__call__`). The relations are the
    instances `Eq`, `Le`, `Ge` and `Complementary`.

    Args:
        symbol: The symbol between the sides, e.g. "=".

    Attributes:
        symbol (str): The symbol.

    Notes:
        Subclasses implement `normal_form`.
    """

    def __init__(self, symbol: str):
        self.symbol = symbol

    def __str__(self) -> str:
        """The symbol."""
        return self.symbol

    def __repr__(self) -> str:
        """The class and symbol, e.g. "Equality('=')"."""
        return f"{type(self).__name__}({self.symbol!r})"

    def __call__(
        self,
        lhs: object,
        rhs: object,
        on: SetNode | None = None,
        name: str | None = None,
    ) -> Constraint:
        """The constraint `lhs` related to `rhs` by this relation.

        Args:
            lhs: The left side; numbers and one-dimensional coordinates are taken
                as expressions.
            rhs: The right side.
            on: The set it holds on; None for a constraint that holds globally, or
                whose set `Constraint.on` gives later.
            name: A label for its text.

        Returns:
            Constraint: The constraint.
        """
        return Constraint(as_expr(lhs), self, as_expr(rhs), on, name)

    @abstractmethod
    def normal_form(
        self, lhs: TermSum, rhs: TermSum
    ) -> tuple[Relation, tuple[TermSum, ...]]:
        """The relation and sides of the normal form of `lhs` related to `rhs`.

        Args:
            lhs: The terms of the left side.
            rhs: The terms of the right side.

        Returns:
            tuple: The relation, then the sides: one residual compared with 0, or
                two sides for a complementarity.
        """


class Equality(Relation):
    """lhs = rhs; its normal form is lhs - rhs = 0, scaled so that the leading
    coefficient is 1."""

    def normal_form(self, lhs, rhs):
        return self, (lhs.minus(rhs).with_leading_one(keep_sign=False),)


class Inequality(Relation):
    """lhs ≤ rhs, or lhs ≥ rhs with `sign` -1; its normal form is a residual ≤ 0,
    scaled so that the leading coefficient is ±1.

    Args:
        symbol: The symbol.
        sign: +1 for ≤, -1 for ≥.

    Attributes:
        sign (int): +1 for ≤, -1 for ≥.
    """

    def __init__(self, symbol: str, sign: int):
        super().__init__(symbol)
        self.sign = sign

    def normal_form(self, lhs, rhs):
        residual = lhs.minus(rhs).scaled(self.sign)
        return Le, (residual.with_leading_one(keep_sign=True),)


class Complementarity(Relation):
    """lhs ⊥ rhs: both sides non-negative and their product zero, e.g. contact; its
    normal form keeps both sides, each scaled so that its leading coefficient is
    ±1, in canonical order."""

    def normal_form(self, lhs, rhs):
        sides = (side.with_leading_one(keep_sign=True) for side in (lhs, rhs))
        return self, tuple(sorted(sides, key=str))


# Named after the math they write, so they are capitalized.
Eq = Equality("=")  # pylint: disable=invalid-name
Le = Inequality("≤", sign=1)  # pylint: disable=invalid-name
Ge = Inequality("≥", sign=-1)  # pylint: disable=invalid-name
Complementary = Complementarity("⊥")  # pylint: disable=invalid-name


@dataclass(frozen=True)
class Constraint:
    """`lhs relation rhs`, required at every point of the set `holds_on`.

    The sides have one shape, where a number fits any shape (`Eq(v, 0)` for a
    vector v). They may vary only with the coordinates of their set, so a
    time-dependent function on a boundary holds on `Gamma × I`; on a slice such as
    `Omega × {t = 0}` they are evaluated at the slice.

    Args:
        lhs: The left side.
        relation: The relation.
        rhs: The right side.
        holds_on: The set it holds on; None for a constraint that holds globally.
        name: A label for its text.

    Attributes:
        lhs (Expr): The left side.
        relation (Relation): The relation.
        rhs (Expr): The right side.
        holds_on (SetNode or None): The set it holds on.
        name (str or None): The label.
        sides (tuple of Expr): `lhs`, then `rhs`.
        free_coordinates (frozenset of Variable): The coordinates a side varies
            with.

    Raises:
        TypeError: For sides that are no expressions, or a relation that is none.
        ShapeError: For sides of different shapes.
        AxisError: For sides that vary with coordinates the set does not have.
    """

    lhs: Expr
    relation: Relation
    rhs: Expr
    holds_on: SetNode | None = None
    name: str | None = None

    def __post_init__(self):
        if not isinstance(self.lhs, Expr) or not isinstance(self.rhs, Expr):
            raise TypeError("Both sides of a constraint are expressions.")
        if not isinstance(self.relation, Relation):
            raise TypeError(f"Expected a Relation, got {self.relation!r}.")
        self._check_shapes()
        if self.holds_on is not None:
            check_set(self.holds_on)
            self.check_coordinates()

    def _check_shapes(self) -> None:
        # Both sides have one shape; a number fits any shape.
        left, right = self.lhs.shape, self.rhs.shape
        if left != right and self.lhs.number is None and self.rhs.number is None:
            raise ShapeError(
                f"The sides of {self._relation_text()} have shapes {left} and {right}; "
                "they need one."
            )

    def on(self, where: SetNode, name: str | None = None) -> Constraint:
        """This constraint holding on the set `where`.

        Args:
            where: The set.
            name: A label for its text; by default its current one.

        Returns:
            Constraint: The constraint on `where`.

        Raises:
            ValueError: If it holds on a set already.
        """
        if self.holds_on is not None:
            raise ValueError(f"{self} holds on a set already.")
        return replace(self, holds_on=where, name=name or self.name)

    @property
    def sides(self) -> tuple[Expr, Expr]:
        return (self.lhs, self.rhs)

    @property
    def free_coordinates(self) -> frozenset[Variable]:
        return self.lhs.free_coordinates | self.rhs.free_coordinates

    def check_coordinates(self) -> None:
        """Raise if a side varies with a coordinate the constraint does not hold
        on: one its set does not have, or any for a constraint without set.

        Raises:
            AxisError: If one does.
        """
        allowed = frozenset() if self.holds_on is None else set(self.holds_on.coordinates)
        extra = self.free_coordinates - allowed
        if not extra:
            return
        names = coordinates_text(extra)
        if self.holds_on is None:
            raise AxisError(
                f"{self._relation_text()} has no set, so it holds globally, but it "
                f"varies with {names}; give its set with on=... or .on(...), or "
                "integrate it."
            )
        raise AxisError(
            f"{self} varies with {names}, which {self.holds_on} does not have; hold it "
            f"on a product with a domain of {names}, e.g. {self.holds_on} × I for time."
        )

    def symbols(self) -> tuple[FunctionSymbol, ...]:
        """The functions in the constraint.

        Returns:
            tuple of FunctionSymbol: The functions, in order of first appearance.
        """
        return tuple(dict.fromkeys(s for side in self.sides for s in side.symbols()))

    def __str__(self) -> str:
        """The constraint in mathematical notation, e.g. "-Δ_x u = f on Omega"."""
        label = f"{self.name}: " if self.name else ""
        where = "globally" if self.holds_on is None else f"on {self.holds_on}"
        return f"{label}{self._relation_text()} {where}"

    def _relation_text(self) -> str:
        # The sides and the relation, without label and set.
        return f"{self.lhs} {self.relation} {self.rhs}"
