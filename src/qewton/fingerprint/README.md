# Fingerprint Submodule

The `fingerprint` module recommends how to solve a task. It describes the task by a
**fingerprint**, a record of named features of its equations, geometry and data. It
then proposes **approaches** (FNO, PCA-Net, PINN, FEM, ...), each with a
**configuration** of hyperparameters that fits the task and the available hardware.
Every proposal states the features and rules it was derived from.

Status: F1 and F2 are implemented: features and fingerprints (`features/`), and
approaches with their conditions and `recommend` (`approaches/`). Configs, resources
and the knowledge base are planned.

```python
from qewton.fingerprint import DataFeature, Fingerprint, recommend

fingerprint = Fingerprint.of(task)       # a Task or an AnalysisContext
print(fingerprint)                       # one line per feature, with its reason
fingerprint[DataFeature.POINTS_FIXED]    # the value of one feature
Fingerprint.from_json(fingerprint.to_json()) == fingerprint

print(recommend(task))                   # every approach, ranked, with its reasons
```

## Adding an approach

An approach is one class in any module that is imported. It states what it needs
(`requires`) and when it works well (`prefers`) as conditions on features:

```python
from qewton.algorithms import PCANet
from qewton.equations.model.task import TaskKind
from qewton.fingerprint import (
    Approach, AtLeast, AtMost, DataFeature, Family, Is, TaskFeature, recommend,
)


class PcaNetApproach(Approach):
    title = "PCA-Net"
    family = Family.OPERATOR_LEARNING
    component = PCANet
    requires = (
        Is(TaskFeature.KIND, TaskKind.LEARNED_MAPPING),
        Is(DataFeature.POINTS_FIXED, True),          # POD needs the same points
    )
    prefers = (AtMost(DataFeature.SAMPLES, 5000),)


print(recommend(task).of(PcaNetApproach))
```

Defining the class registers it; `recommend` then assesses it next to the others. A
fit is UNSUITABLE if a requirement fails, GOOD if every preference holds too, and
POSSIBLE otherwise; within a fit, more preferences held rank first. Each check says
why it held or failed, so `print(recommend(task))` explains the ranking.

- Feature names are enums, one per group: `TaskFeature`, `EquationFeature`,
  `GeometryFeature`, `DataFeature` (`features/names.py`).
- Conditions (`approaches/conditions.py`): `Is`, `Has`, `AtLeast`, `AtMost`, `OneOf`,
  `Includes`, `Excludes`, combined with `&`, `|` and `~` (`AllOf`, `AnyOf`, `Not`).
  Values may be given as the enums of the analysis (`TaskKind`, `PdeType`, ...). A
  feature a task does not have (no data, no equations) fails every condition on it.
- A new kind of condition subclasses `FeatureCondition` (`test` and `describe`) or
  `Condition` (`check`).
- A subclass of a registered approach replaces it, e.g. to change the preferences
  of a built-in one; a class defined again (a re-run notebook cell) replaces itself.
- Families (`Family`) and fits (`Fit`) are enums; add a family member for a new kind
  of method.

The built-in approaches are in `approaches/builtin.py`: finite elements, a PINN with
a fully connected network, a DeepONet from data and a physics-informed DeepONet.

## Knowledge to port

The suggestion rules that `qewton.equations` had before the approaches. Each is
written as when it applied, in features, and what it proposed; it becomes an
approach (a method of its own) or, with F3, a config rule of an approach.

| Rule | When | Proposed | Becomes |
|---|---|---|---|
| LagrangeFem | `EquationFeature.PDE_TYPES` includes elliptic | continuous Lagrange FEM; CG with multigrid, or a direct solver | config of FiniteElements |
| MethodOfLines | includes parabolic | method of lines with implicit time stepping (BDF, Crank-Nicolson) | config of FiniteElements |
| UpwindScheme | includes hyperbolic (transport) | FV or DG with an upwind flux; explicit Runge-Kutta under a CFL limit | approach |
| WaveTimeStepping | includes hyperbolic (wave) | FEM or DG in space with a symplectic or Newmark time stepper | config of FiniteElements |
| DispersiveTimeStepping | includes dispersive | implicit, energy-conserving time stepping (Crank-Nicolson, Newmark) | config of FiniteElements |
| InfSupStablePair | includes saddle point | inf-sup stable pairs (Taylor-Hood); block preconditioner | config of FiniteElements |
| OdeIntegrator | includes ode | an ODE integrator (implicit for stiff problems) | approach |
| PointwiseSolve | includes algebraic | a pointwise solve; boundary conditions do not apply | approach |
| HigherOrderElements | `EquationFeature.MAX_SPACE` is H2 or higher | C1 elements (Argyris, Hermite), C0 interior penalty, or a mixed splitting | config of FiniteElements |
| Newton | `EquationFeature.LINEAR` is False | Newton (or Picard) iteration | solver config |
| ActiveSet | `EquationFeature.INEQUALITIES`; `COMPLEMENTARITY` for semismooth Newton | a projection or active-set method | solver config |
| StationarySolves | time decoupled from the unknowns (no feature yet) | a sequence of stationary solves, one per time | solver config |
| SingleFactorization | `EquationFeature.BATCH_MODES` includes source only | factor the operator once, solve with many right-hand sides | config of FiniteElements |
| WarmStartedActiveSet | batch modes include inequality | solve instances in order, warm-starting each active set | solver config |
| ReducedBasis | batch modes include operator, affine | reduced basis with an offline/online split | approach |
| EmpiricalInterpolation | batch modes include operator, not separable | empirical interpolation (EIM) or a learned surrogate | approach |
| ReferenceDomain | batch modes include geometry | pull back to a reference domain, if the topology is fixed | approach |
| PhysicsInformed | `TaskFeature.TRAINING_MODES` includes physics informed | PINN, VPINN, Deep Ritz (one network over the varying inputs) | PinnWithFcn, PhysicsInformedDeepOnet |
| HybridTraining | training modes include hybrid | residual loss plus a data misfit on the observed set | approach or loss config |
| SupervisedSurrogate | training modes include data driven | supervised regression; operator learning when inputs vary | DataDrivenDeepOnet and the data approaches |
| ValueRegression | inputs and outputs `DataFeature.*_DISCRETIZATIONS` are one value per sample | a Gaussian process, or an MLP for many samples | approach |
| FieldEncoder | outputs one value per sample, inputs fields | an encoder of the input fields (CNN on a grid, PointNet or GNN), then regression | approach |
| FourierNeuralOperator | all fields on grids (`DataFeature.*_DISCRETIZATIONS` grid) | FNO or U-Net, if the grid is evenly spaced | approach (`qewton.algorithms.FNO`) |
| PodRegression | `DataFeature.POINTS_FIXED` | POD of the fields, then regression of the coefficients (PCA-Net, GP) | approach (`qewton.algorithms.PCANet`) |
| DeepOperatorNetwork | output fields | DeepONet: branch net over the inputs, trunk net over the output points | DataDrivenDeepOnet |
| GraphOperator | points that vary per sample, or a mesh | graph neural operator or MeshGraphNet; transformer operators for changing point sets | approach |
| FewSamples | `DataFeature.SAMPLES` below 100 | a Gaussian process or kernel regression (on POD coefficients) | approach or preference |
| StreamedTraining | `DataFeature.IN_MEMORY` is False, or `DataFeature.BYTES` above 4 GB | mini-batches read from storage, without a copy in memory | training config |

## Adding a feature

A feature is a member of a `FeatureName` enum, produced by an extractor:

```python
class SpectrumFeature(FeatureName):
    DECAY = "spectrum.decay"


class SpectrumFeatures(FeatureExtractor):
    produces = tuple(SpectrumFeature)
    needs = (Needs.SAMPLES,)

    def extract(self, source):
        yield self.feature(SpectrumFeature.DECAY, 2.5, "energy decays like k^-2.5")
```

To add a feature to a built-in group, subclass its extractor, add the new names to
`produces` and yield them after the built-in ones.

## Pipeline

```
Task ──► AnalysisContext ──► Fingerprint ──► Approaches ──► Configs ──► Resources ──► Proposals
         (equations)          (features)      (level 1)     (level 2)     (fit)
                                                  ▲             ▲
                                                  └── KnowledgeBase (stored runs)
```

1. **Fingerprint**: feature extractors read the analysis of the task (`qewton.equations`)
   and its data, and produce a flat record of named, typed features.
2. **Approaches**: every registered approach checks the fingerprint. Hard
   requirements decide whether it applies; soft preferences rank it.
3. **Configs**: every applicable approach builds its configuration. Config rules set
   default values and search ranges for its hyperparameters from the fingerprint.
4. **Resources**: each configuration is fitted to the memory and time available,
   shrinking it (batch size, width) or marking it infeasible.
5. **Proposals**: the result, ranked, each with its configuration and its reasons.

The fingerprint is the only input of steps 2 to 5. Approaches and rules never read
the analysis directly, so a fingerprint can be stored and compared without the task.

## Components

All extension points are classes. Defining a subclass registers it (see
`qewton.equations.registry.Registered`).

### Feature and Fingerprint

```python
class Feature:            # name, value, kind (bool, int, float, category, categories),
                          # why, extractor
class Fingerprint:        # the features of one task, by name; versioned; to and from JSON
```

### FeatureExtractor

One subclass per group of features (see "Adding a feature"). It declares the feature
names it produces and what it needs (`Needs`: classifiable equations, samples); it is
skipped when an input is missing. A new kind of input is a new `Needs` member and an
entry in `FingerprintSource.has`.

### Approach

One subclass per method (see "Adding an approach"). It names the qewton component
that implements it and lists its hard requirements and soft preferences as conditions
on features; with F3 it also names its configuration class.

### Config and ConfigRule

A config class lists the hyperparameters of an approach: architecture, training and
loss weights. Each value is a qewton `HyperParameter` (`DiscreteHyperparameter`,
`ContinuousHyperparameter`, `CategoricalHyperparameter`) with a default and a range,
so a config can be passed to the model's constructor as is and tuned by a `Tuner`.

A config rule sets some of these values from the fingerprint and records why. Rules
run in order; a later rule may narrow what an earlier one set.

```python
class PcaNetModesFromSpectrum(ConfigRule):
    approach = PcaNetApproach

    def apply(self, config: PcaNetConfig, fingerprint: Fingerprint) -> Iterator[Reason]: ...
```

### Resources

The hardware and time available: GPU memory, RAM, devices, training time budget.
`Resources.detect()` reads them from the machine; the user can override any of them.
Each approach estimates the memory of a configuration (parameters, activations,
batch). An optional dry run builds the model, runs one batch and measures the peak.

### Recommender and KnowledgeBase

A recommender turns a fingerprint and resources into proposals. The
`HeuristicRecommender` uses the registered approaches and rules. The `KnowledgeBase`
stores runs (fingerprint, approach, configuration, metrics) and recommends the
configurations that worked on similar fingerprints. Proposals from several
recommenders are merged and ranked.

### Proposal

An approach, its fitted configuration, its rank, and the reasons: the features, the
conditions, the config rules and the stored runs it was derived from.

## Features

Each group is one extractor.

**Task**: kind (forward solve, parameter sweep, inverse problem, learned mapping);
numbers of unknowns, varying inputs and observed functions; training mode per unknown.

**Equations** (from `AnalysisContext`): PDE type per block, linearity, highest space
and time orders, number of coupled blocks, nonlocal terms, inequalities, kinds and
counts of conditions, batch modes (how varying inputs enter the operator).

**Geometry**: dimension; continuous or discrete; grid, mesh or point cloud; number of
points and cells; number of boundary parts; whether the domain varies.

**Data, layout** (read from shapes, without loading the data): number of samples,
size in bytes, in memory or read on access, discretization (values, grid, points),
fixed or varying points, resolution, placement on a geometry.

Implemented, one extractor and one enum per group (`features/names.py`):

- `TaskFeature` (`task.*`): kind, equations, time_dependent, unknowns, varying,
  varying_sets, observed, noisy, training_modes;
- `EquationFeature` (`equations.*`): constraints, pde_types, blocks, coupled, linear,
  space_order, time_order, nonlocal, inequalities, complementarity, conditions,
  condition_kinds, conditions_missing, function_spaces, max_space, batch_modes;
- `GeometryFeature` (`geometry.*`): dim, domains, boundary_parts, subdomains,
  interfaces, periodic, discretizations, points.max, varies;
- `DataFeature` (`data.*`): samples, bytes, in_memory, shapes_complete,
  inputs.discretizations, inputs.field, outputs.discretizations, outputs.field,
  points.fixed, points.placed, points.min, points.max.

Counts are plural nouns, booleans adjectives or verbs, sets of categories plural
`*_types`, `*_kinds` or `discretizations`.

**Data, values** (computed from a subsample, `Samples.subsample`):

| Feature | Measured as | Informs |
|---|---|---|
| POD spectrum | singular value decay; modes for 99 % energy | PCA-Net latent size; low rank favours linear and POD methods |
| Linearity | residual of a ridge regression from inputs to outputs | linear operator methods; depth of the network |
| Noise level | difference-based variance estimate, energy at the highest frequencies | regularization, robust losses, early stopping |
| Fourier spectrum | energy per wavenumber, decay rate, energy at the Nyquist frequency | FNO modes; whether the resolution suffices |
| Correlation length | autocorrelation or variogram, relative to the domain size | receptive field: CNN depth, U-Net levels, message passing steps, global vs local operators |
| Value ranges | min, max, mean, std per channel; heavy tails; scale ratio between channels | normalization (standard, min-max, log); output activation |
| Smoothness | spectral decay; norms of finite differences; detected jumps | spectral methods for smooth data, local methods for shocks; activations |
| Intrinsic dimension | effective dimension of the inputs (PCA or nearest neighbours) | size of the encoder; number of samples needed |
| Data sufficiency | learning curve: error of a cheap model (POD + ridge) on growing subsets; samples per intrinsic dimension; coverage of the input space by the samples | whether more data is needed; whether the data supports a deep model; which methods remain sensible |

Grid-based measures (Fourier spectrum) use FFTs. On meshes and point clouds, the
extractor uses graph or variogram estimates, or is skipped.

**Resources**: GPU memory, RAM, devices, time budget.

**Goals** (given by the user): accuracy versus speed, inference time, whether the
model must generalize to unseen parameters.

## Coupling to the library

An approach builds a qewton graph from the task and its configuration:

- **Data-driven approaches** (PCA-Net, FNO, DeepONet, CNN): the model classes in
  `qewton.algorithms.dl_models` take `int | HyperParameter` arguments, so the config
  values are passed on directly. The samples become a `DataNode` through
  `qewton.data`. These approaches come first, as they need nothing from the
  equations beyond the fingerprint.
- **Physics-informed approaches** (PINN, hard-constraint PINN): the residuals come from
  the pointwise lowering of the equations (B5 in
  `equations/backend_coupling_plan.md`) and become `PINNConstraint`s. The loss weights
  are hyperparameters of the config.
- **Classical approaches** (FEM): the weak form from `qewton.equations.compile` is
  lowered to a FEM backend (B1 and B2 in the coupling plan). The config holds element
  order, solver and preconditioner.
- **Tuning**: the hyperparameters of a config form a `HyperParameterDAG`, so an
  approach can be passed to a `Tuner` (grid, random, Optuna) to search its ranges.

## Package layout

```
fingerprint/
    features/       Feature, Fingerprint, FeatureExtractor and the extractors
    data/           measures on samples: spectra, correlation, noise, ranges
    approaches/     Approach, conditions, one module per family
    configs/        Config, ConfigRule, one module per approach
    resources.py    Resources and memory estimates
    recommend.py    Recommender, HeuristicRecommender, Proposal
    knowledge/      KnowledgeBase and stored runs
```

Dependencies: `fingerprint` → `equations` → `data`. Reading samples (`Samples`) is
data access and moves to `qewton.data`. Checking that samples fit a task (shapes
against functions and geometries) stays in `qewton.equations`. Features of the data
and all suggestions live here; `equations` keeps the classification they are read
from.

## Order of work

| # | Content | Done when |
|---|---|---|
| F1 | `Feature`, `Fingerprint`, `FeatureExtractor`; extractors for task, equations, geometry and data layout — done | the fingerprint of every equations fixture serializes to JSON and back |
| F2 | `Approach`, conditions, `recommend`; first approaches (FEM, PINN, DeepONet from data, physics-informed DeepONet) — done | approaches are ranked with their reasons; adding one is one class |
| F3 | `Config`, `ConfigRule` with `HyperParameter` values; configs for PCA-Net, FNO, DeepONet | a proposal's config builds the model and runs one batch |
| F4 | Measures on samples: POD and Fourier spectra, value ranges, noise, linearity, correlation length, smoothness, data sufficiency | features from dummy data with known properties come out as expected; too little data is reported |
| F5 | `Resources`, memory estimates, fitting | proposals respect a given memory limit |
| F6 | Building graphs for data-driven approaches; passing configs to a `Tuner` | a PCA-Net trains end to end from `eq.learn` |
| F7 | PINN and FEM approaches, after the lowering in the coupling plan | a Poisson PINN and a Poisson FEM solve from their proposals |
| F8 | `KnowledgeBase` | a stored run is proposed again for a similar fingerprint |
