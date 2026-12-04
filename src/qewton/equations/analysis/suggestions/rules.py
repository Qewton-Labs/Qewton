"""The built-in suggestion rules.

To add a method, add a `Rule` subclass here, or in any module that is imported. Most
rules belong to a family whose members differ only in data. Such a rule fills in a
small base class instead of writing `check` itself:

- `BlockTypeRule`: a method for each type of coupled block (elliptic, parabolic, ...);
- `BatchModeRule`: a method for each way a parameter enters the equations;
- `TrainingRule`: a method for each kind of data an unknown has;
- `SampleRule`: a method for each way the samples of a learned mapping are laid out.

The order of the classes is the order of the suggestions.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, ClassVar

from qewton.equations.analysis.classification.equations import PdeType
from qewton.equations.analysis.classification.facts import Fact, FindingKind
from qewton.equations.analysis.classification.spaces import FunctionSpace
from qewton.equations.model.layout import Discretization, SampleLayout
from qewton.equations.analysis.structure.batching import BatchMode
from qewton.equations.analysis.suggestions.base import Category, Rule, Suggestion
from qewton.equations.analysis.training import TrainingMode
from qewton.equations.model.constraints import Relation
from qewton.geometries.base import Structure

if TYPE_CHECKING:
    from qewton.equations.analysis.context import AnalysisContext


# Discretization: one method per type of coupled block.


class BlockTypeRule(Rule, register=False):
    """Suggest `method` once if the task has a coupled block of type `kind`.

    The reason given is `why`, or "<kind> block" if it is not set.
    """

    kind: ClassVar[PdeType]
    why: ClassVar[str | None] = None

    def check(self, ctx: AnalysisContext) -> Iterator[Suggestion]:
        blocks = ctx.classification.blocks_of(self.kind)
        if blocks:
            yield self.suggestion(self.why or f"{self.kind.value} block", blocks)


class LagrangeFem(BlockTypeRule):
    kind = PdeType.ELLIPTIC
    method = "continuous Lagrange FEM; CG with multigrid, or a direct solver"


class MethodOfLines(BlockTypeRule):
    kind = PdeType.PARABOLIC
    method = "method of lines with implicit time stepping (BDF, Crank-Nicolson)"


class UpwindScheme(BlockTypeRule):
    kind = PdeType.HYPERBOLIC_TRANSPORT
    method = "FV or DG with an upwind flux; explicit Runge-Kutta under a CFL limit"


class WaveTimeStepping(BlockTypeRule):
    kind = PdeType.HYPERBOLIC_WAVE
    method = "FEM or DG in space with a symplectic or Newmark time stepper"


class DispersiveTimeStepping(BlockTypeRule):
    kind = PdeType.DISPERSIVE
    method = "implicit, energy-conserving time stepping (Crank-Nicolson, Newmark)"


class InfSupStablePair(BlockTypeRule):
    kind = PdeType.SADDLE_POINT
    method = "inf-sup stable pairs (Taylor-Hood); block preconditioner"


class OdeIntegrator(BlockTypeRule):
    kind = PdeType.ODE
    method = "an ODE integrator (implicit for stiff problems)"
    why = "ODE block: no spatial derivative"


class PointwiseSolve(BlockTypeRule):
    kind = PdeType.ALGEBRAIC
    method = "a pointwise solve; boundary conditions do not apply"
    why = "algebraic block: no derivatives"


class HigherOrderElements(Rule):
    """Unknowns that need second derivatives in the weak form (H2 and up)."""

    category = Category.DISCRETIZATION
    method = (
        "C1 elements (Argyris, Hermite), C0 interior penalty, or a mixed splitting "
        "into second-order equations"
    )

    def check(self, ctx: AnalysisContext) -> Iterator[Suggestion]:
        guesses = [
            g for g in ctx.classification.spaces if g.space.rank >= FunctionSpace.H2.rank
        ]
        if guesses:
            names = ", ".join(sorted(g.symbol.name for g in guesses))
            yield self.suggestion(
                f"{names} need second derivatives (H2 or higher)", guesses
            )


# Solvers: what the structure of the equations asks of the solver.


class Newton(Rule):
    category = Category.SOLVER
    method = "Newton (or Picard) iteration"

    def check(self, ctx: AnalysisContext) -> Iterator[Suggestion]:
        if ctx.nonlinear:
            yield self.suggestion("an unknown occurs nonlinearly in the operator")


class ActiveSet(Rule):
    """Inequalities; a complementarity calls for semismooth Newton."""

    category = Category.SOLVER
    method = "a projection or active-set method"

    def check(self, ctx: AnalysisContext) -> Iterator[Suggestion]:
        found = ctx.classification.relations
        if not found:
            return
        why = "a complementarity or inequality constraint"
        if any(i.relation is Relation.COMPLEMENTARITY for i in found):
            yield self.suggestion(why, found, method="active-set or semismooth Newton")
        else:
            yield self.suggestion(why, found)


class StationarySolves(Rule):
    category = Category.SOLVER
    method = "a sequence of stationary solves, one per time"

    def check(self, ctx: AnalysisContext) -> Iterator[Suggestion]:
        time = ctx.problem.time
        if time is not None and time.whole in ctx.decoupled_axes:
            yield self.suggestion(f"no derivative or shift along {time.name}")


# Batching: one method per way a parameter axis enters the problem.


class BatchModeRule(Rule, register=False):
    """Suggest `method` for every parameter axis that enters the problem as `mode`.

    The reason given is "<axis>: <reason>".
    """

    category = Category.BATCH
    mode: ClassVar[BatchMode]
    reason: ClassVar[str]

    def check(self, ctx: AnalysisContext) -> Iterator[Suggestion]:
        for entry in ctx.batching.entries:
            if entry.mode is self.mode:
                name = entry.axis.name
                fact = Fact(
                    FindingKind.BATCH_MODE,
                    name,
                    entry.mode,
                    str(entry),
                    entry.constraints,
                )
                yield self.suggestion(f"{name}: {self.reason}", (fact,))


class SingleFactorization(BatchModeRule):
    mode = BatchMode.SOURCE_ONLY
    method = "factor the operator once, solve with many right-hand sides"
    reason = "it only enters the source part"


class WarmStartedActiveSet(BatchModeRule):
    mode = BatchMode.INEQUALITY
    method = (
        "solve the instances in order, warm-starting each active set from its neighbour"
    )
    reason = "it enters an inequality, so the active set changes with it"


class ReducedBasis(BatchModeRule):
    mode = BatchMode.OPERATOR_AFFINE
    method = "reduced basis with an offline/online split"
    reason = "it enters the operator as a separable factor"


class EmpiricalInterpolation(BatchModeRule):
    mode = BatchMode.OPERATOR_NONLINEAR
    method = "empirical interpolation (EIM) or a learned surrogate"
    reason = "it enters the operator in a way that does not separate"


class ReferenceDomain(BatchModeRule):
    mode = BatchMode.GEOMETRY
    method = "pull back to a reference domain, if the topology is fixed"
    reason = "the domain changes from instance to instance"


# Learning: one method per kind of data an unknown has.


class TrainingRule(Rule, register=False):
    """Suggest `method` for every unknown whose training mode is `mode`.

    Only once samples or varying inputs make learning relevant at all. With varying
    inputs, `batched_method` is suggested instead of `method`.
    """

    category = Category.LEARNING
    mode: ClassVar[TrainingMode]
    batched_method: ClassVar[str]

    def check(self, ctx: AnalysisContext) -> Iterator[Suggestion]:
        task = ctx.task
        if not (task.observed or task.batch_axes):
            return
        method = self.batched_method if task.batch_axes else self.method
        for symbol, mode in ctx.training_modes.items():
            if mode is not self.mode or self.covered(ctx, symbol):
                continue
            name = str(symbol.variable.name)
            data = task.observed.get(symbol)
            why = f"{name}: {mode.value}"
            why += ", no samples" if data is None else f" ({data})"
            if data is not None and data.noisy:
                why += "; noisy samples call for a regularized or robust misfit"
            yield self.suggestion(
                why, (Fact(FindingKind.TRAINING_MODE, name, mode, why),), method
            )

    def covered(self, ctx: AnalysisContext, symbol) -> bool:
        """Whether a more specific rule speaks for this unknown instead."""
        del ctx, symbol
        return False


_ONE_NETWORK = ", one network over the varying inputs"


class PhysicsInformed(TrainingRule):
    mode = TrainingMode.PHYSICS_INFORMED
    method = "physics-informed training (PINN, VPINN, Deep Ritz)"
    batched_method = method + _ONE_NETWORK


class HybridTraining(TrainingRule):
    mode = TrainingMode.HYBRID
    method = "residual loss plus a data misfit on the observed set"
    batched_method = method + _ONE_NETWORK


class SupervisedSurrogate(TrainingRule):
    mode = TrainingMode.DATA_DRIVEN
    method = "supervised regression of a surrogate; equations optional"
    batched_method = "supervised operator learning (FNO, DeepONet); equations optional"

    def covered(self, ctx: AnalysisContext, symbol) -> bool:
        # With its samples read, the rules below say which method and why.
        return symbol in ctx.sample_layouts


# Learning from samples: one method per way the samples are laid out.


class SampleRule(Rule, register=False):
    """Suggest `method` for a learned mapping whose sampled outputs and inputs fit.

    `reason` gets the layouts of the sampled inputs and outputs and returns why the
    method applies, or None if it does not.
    """

    category = Category.LEARNING

    def check(self, ctx: AnalysisContext) -> Iterator[Suggestion]:
        mapping = ctx.task.mapping
        if mapping is None:
            return
        inputs, outputs = ctx.sample_layouts.sides(mapping)
        if not outputs:
            return
        why = self.reason(inputs, outputs, ctx)
        if why is not None:
            facts = [
                Fact(FindingKind.SAMPLE_LAYOUT, lay.name, lay.where(), why)
                for lay in outputs
            ]
            yield self.suggestion(why, facts)

    def reason(
        self,
        inputs: list[SampleLayout],
        outputs: list[SampleLayout],
        ctx: AnalysisContext,
    ) -> str | None:
        """Why the method fits sampled `inputs` and `outputs` (at least one), or
        None if it does not; `ctx` gives the rest of the analysis."""
        raise NotImplementedError


def _names(layouts: list[SampleLayout]) -> str:
    return ", ".join(layout.name for layout in layouts)


def _fields(layouts: list[SampleLayout]) -> list[SampleLayout]:
    return [layout for layout in layouts if layout.field]


def _described(layouts: list[SampleLayout]) -> str:
    """The layouts as one phrase, grouped by where they sit."""
    groups: dict[tuple, list[SampleLayout]] = {}
    for layout in layouts:
        key = (layout.discretization, layout.sizes, layout.on, layout.structure)
        groups.setdefault(key, []).append(layout)
    return "; ".join(f"{_names(group)}: {group[0].where()}" for group in groups.values())


class ValueRegression(SampleRule):
    method = "regression: a Gaussian process, or an MLP for many samples"

    def reason(self, inputs, outputs, ctx):
        if _fields(inputs + outputs):
            return None
        return f"{_names(inputs + outputs)}: one value per sample"


class FieldEncoder(SampleRule):
    method = (
        "an encoder of the input fields (CNN on a grid, PointNet or GNN on points), "
        "then regression"
    )

    def reason(self, inputs, outputs, ctx):
        fields = _fields(inputs)
        if _fields(outputs) or not fields:
            return None
        return f"{_names(outputs)}: one value per sample, from {_described(fields)}"


class FourierNeuralOperator(SampleRule):
    method = "Fourier neural operator or U-Net on the grid, if it is evenly spaced"

    def reason(self, inputs, outputs, ctx):
        fields = _fields(inputs + outputs)
        if not _fields(outputs) or any(
            f.discretization is not Discretization.GRID for f in fields
        ):
            return None
        why = _described(fields)
        if any(f.varies for f in fields):
            why += "; an FNO learns across resolutions"
        return why


class PodRegression(SampleRule):
    method = (
        "POD of the fields, then regression of the coefficients "
        "(PCA-Net, or a Gaussian process)"
    )

    def reason(self, inputs, outputs, ctx):
        fields = _fields(inputs + outputs)
        if not _fields(outputs) or any(f.varies for f in fields):
            return None
        known = all(f.positions_known for f in fields)
        same = "the same in every sample" if known else "if the same in every sample"
        return f"{_described(fields)}, {same}"


class DeepOperatorNetwork(SampleRule):
    method = "DeepONet: a branch net over the inputs, a trunk net over the output points"

    def reason(self, inputs, outputs, ctx):
        fields = _fields(outputs)
        if not fields or any(f.varies for f in inputs):
            return None
        why = _described(fields)
        unplaced = [f for f in fields if not f.positions_known]
        if unplaced:
            why += (
                f"; the trunk needs the coordinates of the points of {_names(unplaced)}: "
                "give the set they lie on, learn(on=...)"
            )
        return why


class GraphOperator(SampleRule):
    method = (
        "a graph neural operator or MeshGraphNet; "
        "a transformer operator (GNOT, Transolver) for changing point sets"
    )

    def reason(self, inputs, outputs, ctx):
        fields = _fields(inputs + outputs)
        if not _fields(outputs):
            return None
        chosen = [
            f
            for f in fields
            if f.varies
            or f.structure is Structure.MESH
            or (f.discretization is Discretization.POINTS and not f.placed)
        ]
        return _described(chosen) if chosen else None


# Below this many samples, deep operators rarely beat kernel methods.
FEW_SAMPLES = 100
# Above this many bytes, the data is not copied into memory for training.
LARGE_DATA = 4 * 10**9


class FewSamples(SampleRule):
    method = "a Gaussian process or kernel regression (on POD coefficients for fields)"

    def reason(self, inputs, outputs, ctx):
        count = ctx.task.sample_count
        if count is None or count >= FEW_SAMPLES:
            return None
        return f"only {count} samples; deep operators need more"


class StreamedTraining(SampleRule):
    method = "train on mini-batches read from storage, without a copy in memory"

    def reason(self, inputs, outputs, ctx):
        layouts = ctx.sample_layouts
        if layouts.read_on_access:
            return f"{_names(list(layouts.read_on_access))}: read on access"
        total = layouts.nbytes
        if total is not None and total > LARGE_DATA:
            return f"{total / 1e9:.1f} GB of samples"
        return None
