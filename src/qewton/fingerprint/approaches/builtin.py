"""The built-in approaches.

Each approach states what it needs (`requires`) and when it works well (`prefers`)
as conditions on features. To add one, subclass `Approach` in any module that is
imported; see the README.
"""

from __future__ import annotations

from qewton.algorithms import FCN, FCNDeepONet
from qewton.backends import FEMBackend
from qewton.equations.model.task import TaskKind
from qewton.fingerprint.approaches.approach import Approach, Family
from qewton.fingerprint.approaches.conditions import AtLeast, AtMost, Has, Is, OneOf
from qewton.fingerprint.features.names import (
    DataFeature,
    EquationFeature,
    GeometryFeature,
    TaskFeature,
)

# Conditions shared by several approaches.
HAS_EQUATIONS = (Is(TaskFeature.EQUATIONS, True), Has(EquationFeature.CONSTRAINTS))
NO_INEQUALITIES = Is(EquationFeature.INEQUALITIES, False)
LOCAL = Is(EquationFeature.NONLOCAL, False)
ALL_CONDITIONS = Is(EquationFeature.CONDITIONS_MISSING, 0)
VARYING_INPUTS = AtLeast(TaskFeature.VARYING, 1)


class FiniteElements(Approach):
    """A mesh-based solve of the weak form, once per instance."""

    title = "Finite elements"
    family = Family.CLASSICAL
    component = FEMBackend
    requires = HAS_EQUATIONS + (AtMost(GeometryFeature.DIM, 3),)
    prefers = (
        OneOf(TaskFeature.KIND, (TaskKind.FORWARD, TaskKind.PARAMETER_SWEEP)),
        Is(EquationFeature.LINEAR, True),
        LOCAL,
        NO_INEQUALITIES,
        ALL_CONDITIONS,
        AtMost(EquationFeature.SPACE_ORDER, 2),
    )


class PinnWithFcn(Approach):
    """A fully connected network trained on the residuals of the equations, for one
    instance; observations enter as a data misfit."""

    title = "PINN with a fully connected network"
    family = Family.PHYSICS_INFORMED
    component = FCN
    requires = HAS_EQUATIONS
    prefers = (
        OneOf(TaskFeature.KIND, (TaskKind.FORWARD, TaskKind.INVERSE)),
        NO_INEQUALITIES,
        LOCAL,
        ALL_CONDITIONS,
        AtMost(EquationFeature.SPACE_ORDER, 4),
    )


class DataDrivenDeepOnet(Approach):
    """A DeepONet learned from samples: a branch net over the inputs, a trunk net over
    the coordinates of the output points."""

    title = "DeepONet from data"
    family = Family.OPERATOR_LEARNING
    component = FCNDeepONet
    requires = (
        Is(TaskFeature.KIND, TaskKind.LEARNED_MAPPING),
        Is(DataFeature.OUTPUTS_FIELD, True),
    )
    prefers = (
        AtLeast(DataFeature.SAMPLES, 100),
        Is(DataFeature.POINTS_FIXED, True),
        Is(DataFeature.POINTS_PLACED, True),
        Is(TaskFeature.NOISY, False),
    )


class PhysicsInformedDeepOnet(Approach):
    """A DeepONet over varying inputs, trained on the residuals of the equations and
    on samples where there are some."""

    title = "Physics-informed DeepONet"
    family = Family.PHYSICS_INFORMED_OPERATOR
    component = FCNDeepONet
    requires = HAS_EQUATIONS + (VARYING_INPUTS,)
    prefers = (
        NO_INEQUALITIES,
        LOCAL,
        ALL_CONDITIONS,
        AtMost(EquationFeature.SPACE_ORDER, 4),
        Is(GeometryFeature.VARIES, False),
    )
