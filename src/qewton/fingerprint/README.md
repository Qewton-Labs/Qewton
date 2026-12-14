# Fingerprint Submodule

The `fingerprint` module recommends how to solve a task. It describes the task by a
**fingerprint**, a record of named features of its equations, geometry and data. It
then proposes **approaches** (FNO, PCA-Net, PINN, FEM, ...), each with a
**configuration** of hyperparameters that fits the task and the available hardware.
Every proposal states the features and rules it was derived from.

Status: F1 and F2 are implemented: features and fingerprints (`features/`), and
approaches with their conditions and `recommend` (`approaches/`). Of F3, the
measures on the values of the samples (`measures/`) and the ranking by graded,
weighted preferences are implemented; configs, resources and the knowledge base are
planned.

```python
from qewton.fingerprint import DataAnalysis, DataFeature, Fingerprint, recommend

fingerprint = Fingerprint.of(task)       # a Task or an AnalysisContext
print(fingerprint)                       # one line per feature, with its reason
fingerprint[DataFeature.POINTS_FIXED]    # the value of one feature
Fingerprint.from_json(fingerprint.to_json()) == fingerprint
qewton.config.save(fingerprint, path)    # saved like any Serializable

print(recommend(task))                   # every approach, ranked, with its reasons

# Measure the values of the data too (on 100 drawn samples by default):
print(recommend(task, analysis=DataAnalysis(samples=200)))
```

## Adding an approach

An approach is one class in any module that is imported. It states what it needs
(`requires`) and when it works well (`prefers`) as conditions on features. The
built-in PCA-Net (`approaches/builtin.py`):

```python
from qewton.algorithms import PCANet
from qewton.equations import TaskKind
from qewton.fingerprint import (
    Approach, DataFeature, Family, Higher, Is, Lower, MappingFeature, PodFeature,
    TaskFeature,
)


class PCANetApproach(Approach):
    title = "PCA Network"
    family = Family.OPERATOR_LEARNING
    component = PCANet
    requires = (
        Is(TaskFeature.KIND, TaskKind.LEARNED_MAPPING),
        Is(DataFeature.INPUTS_FIELD, True),
        Is(DataFeature.OUTPUTS_FIELD, True),
        Is(DataFeature.POINTS_FIXED, True),          # PCA needs the same points
    )
    prefers = (
        Lower(PodFeature.OUTPUTS_RANK_SHARE, good=0.05, bad=0.5, weight=3),
        Lower(PodFeature.INPUTS_RANK_SHARE, good=0.05, bad=0.5, weight=2),
        Higher(MappingFeature.LINEAR_SCORE, good=0.9, bad=0.3),
        Higher(DataFeature.SAMPLES, good=500, bad=50),
    )
```

Defining the class registers it; `recommend` then assesses it next to the others:

- **Requirements** hold or not. If one fails, the approach is UNSUITABLE and lists
  what it misses; otherwise it is SUITABLE.
- **Preferences** score a suitable approach. Each gives evidence from -1 (fails
  clearly) to +1 (holds clearly), times its `weight` (1 by default; 1 for a minor
  point, 2 for an important one, 3 for a strong one). `Is`, `AtLeast` and the other
  conditions that hold or not give +1 or -1. `Lower(feature, good, bad)` and
  `Higher(feature, good, bad)` are graded: +1 at `good` or beyond, -1 at `bad` or
  beyond, linear in between; linear in the logarithm if `good` and `bad` are
  positive and a factor of 10 or more apart (sample counts), or as `log=` says.
- A preference whose feature is not known (no data analysis ran, no equations)
  adds 0 and shows "?". The score is the sum of the points, so measured evidence
  for an approach lifts it above one about which nothing is known. Suitable
  approaches rank by score.
- Prefer features that do not depend on the size of the problem: shares such as
  `pod.outputs.rank_share`, `fourier.outputs.mode_share` and `fourier.outputs.tail`
  read the same in 1D and 3D and at any resolution, so their thresholds do too.
  Counts (`pod.outputs.modes`) are for configurations.

Each check says why it held or failed and how many points it gave, so
`print(recommend(task, analysis=DataAnalysis()))` explains the ranking:

```
PCA Network (PCANet) [operator learning]: suitable, score +5.9 (4 of 4 preferences known)
   +2.5  pod.outputs.rank_share is 0.0612 (good at 0.05 or less, bad at 0.5 or more)
   +1.6  pod.inputs.rank_share is 0.0612 (good at 0.05 or less, bad at 0.5 or more)
   +1.0  mapping.linear_score is 1.0 (good at 0.9 or more, bad at 0.3 or less)
   +0.8  data.samples is 400 (good at 500 or more, bad at 50 or less)
DeepONet from data (FCNDeepONet) [operator learning]: suitable, score +3.2 (4 of 4 preferences known)
   +0.2  data.samples is 400 (good at 1000 or more, bad at 100 or less)
   ...
```

- Feature names are enums, one per group: `TaskFeature`, `EquationFeature`,
  `GeometryFeature`, `DataFeature` (`features/names.py`), and those of the measures
  (`PodFeature`, `FourierFeature`, ...) in their measure modules. Each member
  documents its feature: `print(DataFeature.catalog())` lists a group with the type, meaning and
  allowed values of every feature, `print(FeatureName.catalog())` all of them, and
  `DataFeature.SAMPLES.describe()` one.
- A condition is checked against its feature when it is made: `AtLeast` on a bool,
  or `Includes(EquationFeature.PDE_TYPES, "eliptic")`, raises at once.
- Conditions (`approaches/conditions.py`): `Is`, `Has`, `AtLeast`, `AtMost`, `OneOf`,
  `Includes`, `Excludes`, the graded `Lower` and `Higher`, combined with `&`, `|`
  and `~` (`AllOf`, `AnyOf`, `Not`; the evidence of `AllOf` is the weakest of its
  parts, of `AnyOf` the strongest), and `When(condition, applies)`, which checks
  `condition` only where `applies` holds and gives no evidence elsewhere (a
  preference that matters in 3D only). Values may be given as the enums of the analysis
  (`TaskKind`, `PdeType`, ...). A feature a task does not have (no data, no
  equations) fails every requirement on it.
- Requirements are neither graded nor weighted, and the weight of a combination is
  set on it (`AllOf((a, b), weight=2)`), not on its parts; both raise at once.
- A new kind of condition subclasses `FeatureCondition` (`test` and `describe`),
  `Graded`, or `Condition` (`check`, returning a `Check` with its evidence).
- A subclass of a registered approach replaces it, e.g. to change the preferences
  of a built-in one; a class defined again (a re-run notebook cell) replaces itself.
- Families (`Family`) and fits (`Fit`) are enums; add a family member for a new kind
  of method.

### Settings

A suitable approach also suggests first values for the parameters of its component
(`Approach.settings(fingerprint)`, none by default). Each `Setting` has a `name`, a
`value` (None, printed "?", if a feature it reads is not known) and why; they are
printed after the preferences:

```
PCA Network (PCANet) [operator learning]: suitable, score +8.2 (5 of 5 preferences known)
   ...
  settings:
    pca_n_input = 4  (pod.inputs.modes = 4)
    pca_n_output = 8  (2 x pod.outputs.modes = 4)
    fcn_hidden_layers = 1  (linear: a linear fit reaches R² 1.00)
    fcn_hidden_neurons = 32  (4 per mode of the wider side (8), rounded up to a power of two)
    normalize_data = True  (values.scale_ratio = 36.1, above 10)
```

They are a starting point to tune from, not tuned values. The rules of the built-in
networks, with their numbers as class constants a subclass can change:

- **Nonlinearity** (`Nonlinearity.of`) sets the depth of every network: from
  `mapping.linear_score` (LINEAR from R² 0.99, WEAK from 0.9, MODERATE from 0.5,
  else STRONG); without a data analysis, LINEAR for linear equations whose varying
  inputs enter the source only, else MODERATE as a guess.
- **PCA-Net**: `pca_n_input` = `pod.inputs.modes`; `pca_n_output` = twice
  `pod.outputs.modes` (the output error is at least what its modes leave out), at
  most one per sample; `fcn_hidden_layers` 1 to 4 by nonlinearity;
  `fcn_hidden_neurons` 4 per mode of the wider side as a power of two in 32 to 512;
  `normalize_data` if `values.scale_ratio` is above 10 or not known.
- **FNO**: `n_modes` = twice the larger of `fourier.inputs.modes` and
  `fourier.outputs.modes` on each spatial axis (FNO counts the wavenumbers with both
  signs); `n_layers` 2 to 5 and `hidden_channels` 32 or 64 by nonlinearity.
- **PINN**: `activation` Tanh (smooth, so the derivatives in the residual do not
  vanish); `n_hidden_layers` 4 for linear and 6 for nonlinear equations;
  `hidden_neurons` 32 per input coordinate (space and time); collocation points 100
  along each coordinate of a set, at most 100000: per bulk equation on the domain,
  per condition on a set one coordinate lower.

The built-in approaches are in `approaches/builtin.py`: finite elements, a PINN with
a fully connected network, a DeepONet from data, a physics-informed DeepONet,
PCA-Net and FNO.

## Knowledge to port

The suggestion rules that `qewton.equations` had before the approaches. Each is
written as when it applied, in features, and what it proposed; it becomes an
approach (a method of its own) or, with F4, a config rule of an approach.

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
| HigherOrderElements | `EquationFeature.MAX_SPACE_ORDER` is at least 2 | C1 elements (Argyris, Hermite), C0 interior penalty, or a mixed splitting | config of FiniteElements |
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
| FourierNeuralOperator | all fields on grids (`DataFeature.*_DISCRETIZATIONS` grid), `DataFeature.GRIDS_SPACING` even (or unknown); prefers smooth fields (`FourierFeature.*_REGULARITY`), few modes (`*_MODE_SHARE`), periodic fields | FNO or U-Net | approach (`qewton.algorithms.FNO`) |
| PodRegression | `DataFeature.POINTS_FIXED` | POD of the fields, then regression of the coefficients (PCA-Net, GP) | approach (`qewton.algorithms.PCANet`) |
| DeepOperatorNetwork | output fields | DeepONet: branch net over the inputs, trunk net over the output points | DataDrivenDeepOnet |
| GraphOperator | points that vary per sample, or a mesh | graph neural operator or MeshGraphNet; transformer operators for changing point sets | approach |
| FewSamples | `DataFeature.SAMPLES` below 100 | a Gaussian process or kernel regression (on POD coefficients) | approach or preference |
| StreamedTraining | `DataFeature.IN_MEMORY` is False, or `DataFeature.BYTES` above 4 GB | mini-batches read from storage, without a copy in memory | training config |

## Adding a feature

A feature is a member of a `FeatureName` enum, produced by an extractor:

```python
class SpectrumFeature(FeatureName):
    """Features of the singular value spectrum of the samples."""

    DECAY = (
        "spectrum.decay",
        FeatureKind.FLOAT,
        "The exponent p of the singular value decay k^-p.",
    )


class SpectrumFeatures(FeatureExtractor):
    produces = tuple(SpectrumFeature)
    needs = (Needs.SAMPLES,)

    def extract(self, source):
        yield self.feature(SpectrumFeature.DECAY, 2.5, "energy decays like k^-2.5")
```

A member is its dotted path, the `FeatureKind` of its value, a description and, for
categories, the enum (or tuple of values) of the values it can take. The extractor
must yield values of that kind and among those values, or a FeatureError says which
feature is wrong; `SpectrumFeature.DECAY.feature(2.5)` makes a feature the same way.
A description may name constants of the extractor that produces the feature, as
`"{extractor.LEVEL:.0%} of the energy"`: they are filled in from the registered
extractor, so a subclass that changes the constant changes the text, and an
extractor without the constant is refused when it is defined. To add a feature to a built-in group, subclass its extractor, add
the new names to `produces` and yield them after the built-in ones. A feature read
from the values of the samples is a measure instead (see below).

## Measuring the data

An extractor reads the shapes of the data only. The values are read by a data
analysis, which runs only when asked for:

```python
from qewton.backends.torch.base import TorchBackend
from qewton.fingerprint import DataAnalysis, Fingerprint, FourierSpectrum, PodSpectrum

Fingerprint.of(task, analysis=DataAnalysis())          # every measure, 100 samples
DataAnalysis(samples=500, measures=[PodSpectrum, FourierSpectrum], seed=1)
DataAnalysis(backend=TorchBackend)                     # compute with torch
```

- **Samples**: up to `samples` samples are drawn of each sampled function, without
  replacement. When inputs and outputs pair up, up to `samples` instances are drawn,
  an index per batch axis the outputs vary along, and each function draws its
  samples at them: for u_ij over a_i and f_j, the drawn u_ij with the a_i and f_j
  of the same indices (`SampledValues.pairing`). The number used is reported
  last, in `analysis.samples` ("100 of 2000 samples, drawn with seed 0"), with the
  backend, the measures that ran (`analysis.measures`) and those that could not
  run or did not read some function (`analysis.skipped`, the reasons in `why`).
  `print(recommend(...))` ends with them.
- **Inputs and outputs**: the varying functions and the unknowns with data, so the
  data of any task is measured, not only that of `learn`: a parameter sweep with
  arrays, the observations of an inverse problem. Measures of how outputs follow
  from inputs (`Linearity`, `LearningCurve`) need the samples to pair up: every
  output varies along the same batch axes, and every input along some of them (as
  for `learn`, or observations of every combination of two parameters); otherwise
  they are skipped with the reason.
- **Layouts**: each measure declares what it needs of a function (`NEEDS`, members
  of `SampleNeed`, and `LEAST` drawn samples; see `Requirement`). Measures that
  need a grid (`FourierSpectrum`, `NoiseLevel`) skip meshes and point clouds;
  `PodSpectrum` and `IntrinsicDimension` need the same points in every sample
  (`FIXED`), and `CorrelationLength` also their positions (`POSITIONS_KNOWN`: a
  grid, or the geometry of the configuration or of the set), so it measures grids,
  meshes and point clouds alike. An approach for meshes (a GNN, a transformer operator) is
  assessed from these and the layout features.
- **Backends**: the drawn samples become tensors of one computing backend, by
  default that of the data (numpy if the functions use different ones), and the
  measures compute through `backend.math` and `backend.linalg` (Gram matrices,
  SVD, FFT, kernel ridge regression), on the device the data is on. Only results of
  one value per sample or per wavenumber are read back to numpy.

The built-in measures (`measures/methods/`, one module each) and their features. A
measure of the inputs and the outputs apart is a `SidedMeasure`, which names its
features per side in `SIDES`; a measure of the mapping is a `PairedMeasure`.

| Measure | Features | Measured as |
|---|---|---|
| `ValueRanges` | `values.finite`, `values.constant`, `values.scale_ratio` | NaN and infinity; functions equal in every sample; largest over smallest standard deviation of a component |
| `PodSpectrum` | `pod.{inputs,outputs}.modes`, `.rank_share`, `.resolved` | modes for `LEVEL` of the variance (`PodShares`, from the SVD of the Gram matrix of the samples); as a share of min(samples - 1, values per sample); resolved if there are `SAMPLES_PER_MODE` samples per mode |
| `FourierSpectrum` | `fourier.{inputs,outputs}.modes`, `.mode_share`, `.tail`, `.periodic`, `.decay`, `.regularity` | modes per grid axis for `LEVEL` of the energy, also as a share of the resolved wavenumbers; share of energy above `AxisSpectrum.TAIL_FROM` of the resolved wavenumbers; jump across the ends of each axis; exponent p of E ~ k^-p over the middle wavenumbers of the field times a window that vanishes at the ends, and from it smooth, kinks (p ≈ 4), jumps (p ≈ 2) or rough |
| `NoiseLevel` | `noise.{inputs,outputs}.level` | noise from differences of order 1 to `ORDERS` between neighbours, relative to the field |
| `CorrelationLength` | `correlation.{inputs,outputs}.length`, `.resolution` | distance at which the correlation of the values at two points across the samples falls below `FALLS_TO`, averaged in `BINS` bins of distance over up to `POINTS` points, as a share of the extent; points per correlation length |
| `IntrinsicDimension` | `manifold.{inputs,outputs}.dimension`, `.curved` | TwoNN: from the ratio of the distances of each sample to its second and first nearest neighbour; curved if `LEVEL` of the variance needs more than `flat_modes(d)` = 2 d + 1 principal components |
| `Linearity` | `mapping.linear_score` | held-out R² of ridge regression with a linear kernel, on `KernelRidge.FOLDS` folds |
| `LearningCurve` | `mapping.kernel_score`, `mapping.gain` | held-out R² with a Gaussian kernel; rise of the better score from `PART` of the training samples to all of them |

The constants and their defaults are listed in
[features/README.md](features/README.md).

A measure is a `Measure` subclass (`measures/measure.py`), registered apart from the
extractors. It declares what it needs of a function (`NEEDS`, `LEAST`), says in
`skip` why it cannot run on the drawn values at all, and yields its features from
`measure(values)`; `values.select(measure.requirement, side)` picks the sampled
functions it can read, `skipped` lists those it did not read, and `values.calc`
computes on their backend.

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
`qewton.config.Registered`).

### Feature and Fingerprint

```python
class Feature:            # name, value, kind (bool, int, float, category, categories),
                          # why, extractor
class Fingerprint:        # the features of one task, by name; versioned; saved as a
                          # JsonSerializable (qewton.config.save), JSON as text
```

### FeatureExtractor

One subclass per group of features (see "Adding a feature"). It declares the feature
names it produces and what it needs (`Needs`: classifiable equations, samples); it is
skipped when an input is missing, with a logged warning if it was asked for by
`Fingerprint.of(task, extractors=...)`. A new kind of input is a new `Needs` member
with its test of a `FingerprintSource`.

### Approach

One subclass per method (see "Adding an approach"). It names the qewton component
that implements it and lists its hard requirements and soft preferences as conditions
on features; with F4 it also names its configuration class.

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

Each group is one extractor. [features/README.md](features/README.md) is the
reference: which class produces each group, how the measures compute their features
and with which constants, the building blocks of measures (`Calculator`,
`KernelRidge`, `GridSpectra`, ...) and the conditions approaches state on features.
Every feature is documented in [features/names.py](features/names.py) or, for the
measures, in its measure module.

**Task**: kind (forward solve, parameter sweep, inverse problem, learned mapping);
numbers of unknowns, varying inputs and observed functions; training mode per unknown.

**Equations** (from `AnalysisContext`): PDE type per block, linearity, highest space
and time orders, number of coupled blocks, nonlocal terms, inequalities, kinds and
counts of conditions, batch modes (how varying inputs enter the operator).

**Geometry**: dimension; continuous or discrete; grid, mesh or point cloud; number of
points and cells; number of boundary parts; whether the domain varies.

**Data, layout** (read from shapes, without loading the data): number of samples,
size in bytes, in memory or read on access, discretization (values, grid, points),
fixed or varying points, resolution, placement on a geometry. Which axis of the data
holds which coordinate comes from the `DataConfiguration` of its `FunctionData`, or
else from the order of the function's inputs (see `equations/model/axes.py`); the
measures draw the samples in that order.

Implemented: one extractor and one enum per group (`features/names.py` and the
measure modules), `task.*`,
`equations.*`, `geometry.*` and `data.*`; `data.grids.spacing` tells evenly spaced
grids (from their geometry) from uneven ones and from grids without a geometry. The meaning, type and values of each
feature are listed by `print(FeatureName.catalog())`.

Counts are plural nouns, booleans adjectives or verbs, sets of categories plural
`*_types`, `*_kinds` or `discretizations`.

**Data, values** (computed from a subsample by a `DataAnalysis`; implemented: POD
and Fourier spectra with the decay and regularity, linearity, noise level, value
ranges, correlation length, intrinsic dimension, and the learning curve of data
sufficiency):

| Feature | Measured as | Informs |
|---|---|---|
| POD spectrum | singular value decay; modes for `LEVEL` of the energy | PCA-Net latent size; low rank favours linear and POD methods |
| Linearity | residual of a ridge regression from inputs to outputs | linear operator methods; depth of the network |
| Noise level | difference-based variance estimate, energy at the highest frequencies | regularization, robust losses, early stopping |
| Fourier spectrum | energy per wavenumber, decay rate, energy at the Nyquist frequency | FNO modes; whether the resolution suffices |
| Correlation length | autocorrelation or variogram, relative to the domain size | receptive field: CNN depth, U-Net levels, message passing steps, global vs local operators |
| Value ranges | min, max, mean, std per channel; heavy tails; scale ratio between channels | normalization (standard, min-max, log); output activation |
| Smoothness | spectral decay; norms of finite differences; detected jumps | spectral methods for smooth data, local methods for shocks; activations |
| Intrinsic dimension | effective dimension of the inputs (PCA or nearest neighbours) | size of the encoder; number of samples needed |
| Data sufficiency | learning curve: error of a cheap model (POD + ridge) on growing subsets; samples per intrinsic dimension; coverage of the input space by the samples | whether more data is needed; whether the data supports a deep model; which methods remain sensible |

Grid-based measures (Fourier spectrum, noise level) use FFTs and differences
between neighbours, and skip meshes and point clouds; the correlation length is
read from point pairs and covers those too. Smoothness on meshes and point clouds
(differences along their edges) is not measured yet.

**Resources**: GPU memory, RAM, devices, time budget.

**Goals** (given by the user): accuracy versus speed, inference time, whether the
model must generalize to unseen parameters. A goal only filters: an approach that
misses one is still listed, marked as excluded by that goal with the reason, so the
user can see what relaxing it would allow.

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
    measures/       DataAnalysis, Measure and the measures on drawn samples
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
| F3 | Measures on samples: POD and Fourier spectra, value ranges, noise, linearity, data sufficiency; weighted and graded preferences, so measured properties rank the approaches; correlation length, smoothness (decay and regularity), intrinsic dimension, grid spacing — done; an FNO approach (next) | features from dummy data with known properties come out as expected; too little data is reported; on dummy data with a fast POD decay PCA-Net ranks first, on smooth periodic grid data FNO |
| F4 | `Config`, `ConfigRule` with `HyperParameter` values, set from the measures of F3; configs for PCA-Net, FNO, DeepONet | a proposal's config builds the model and runs one batch |
| F5 | `Resources`, memory estimates, fitting | proposals respect a given memory limit |
| F6 | Building graphs for data-driven approaches; passing configs to a `Tuner` | a PCA-Net trains end to end from `eq.learn` |
| F7 | PINN and FEM approaches, after the lowering in the coupling plan | a Poisson PINN and a Poisson FEM solve from their proposals |
| F8 | `KnowledgeBase` | a stored run is proposed again for a similar fingerprint |

## Open problems

- **Memory of a data analysis.** `SampledValues.draw` holds the drawn samples of
  every function at once, as float64 tensors: 100 samples of a 256³ field take
  13 GB. A cap (`DataAnalysis(memory=...)`, or the limit of `Resources` from F5)
  should draw fewer samples when they would not fit, or measure one function at a
  time and release it, and say so in `analysis.samples`.
- **What the equations say about the solutions.** The equations decide which
  approaches are possible (equations at all, linearity, space order, nonlocal
  terms, inequalities, missing conditions), not which work well: `pde_types`,
  `function_spaces` and `batch_modes` are extracted but no approach uses them, and
  the measures do not know the equations. Without a database of results, four
  sources can say more:
  - *Priors from the type, each with its reason.* Elliptic: the solution is about
    two orders smoother than its data and depends on all of it, POD of a
    parametric family decays fast, so global operators (FNO, POD) suit it.
    Parabolic: high modes decay in time, and after the diffusion time L²/ν little
    is left. Transport and waves: discontinuities are kept, propagation is local
    with a finite speed, and POD decays slowly (Kolmogorov barrier), so linear
    reductions (PCA-Net, reduced bases) struggle. Convective nonlinearity
    (u·grad u): shocks, and turbulence at high Reynolds numbers.
  - *Dimensionless numbers.* The structure analysis knows which coefficient
    multiplies which order of derivative; fixed values or `Range`s give their
    sizes and the geometry a length, so ranges of Péclet or Reynolds numbers
    follow. A small coefficient on the highest derivative (a singular
    perturbation) means boundary layers, fine resolution and trouble for PINNs.
  - *Pilot solves.* With equations but no data, a few coarse FEM solves over the
    parameter ranges give samples the measures can read: a stand-in for a
    database in forward problems and sweeps.
  - *Measures that know the equations.* The residual of the equations on the
    data (consistent? how noisy? will physics-informed training fight the data?);
    the largest gradient relative to the range of values (shocks, boundary
    layers); the slope of the Fourier tail (k^-5/3 for turbulence); the
    sensitivity of outputs to nearby inputs (chaos).

  A first step: priors for the types `pde_types` already tells, the
  dimensionless numbers, and the residual. A `KnowledgeBase` (F8) of results
  later calibrates the weights.
- **Kinds of inverse problems.** `task.kind` is inverse as soon as an unknown has
  data that is not one sample per instance (samples per instance of the varying
  inputs make a learned mapping, `Task.observed_per_instance`), and
  `task.training_modes` tells data on the whole domain (data driven) from data on a
  part (hybrid). Within that, approaches would need to know which
  problem it is: the equations determine the unknowns and the data adds
  observations (state estimation, `equations.conditions_missing == 0`); the data
  replaces missing conditions (data completion, ill-posed); or an unknown without
  data is inferred from observed ones (parameter identification). Possible
  features: `task.observed_everywhere`, `task.inferred`, `task.determined`, and a
  warning for an unknown whose data covers its whole domain (it is an input, so
  `varying` or `fixed`). Data given without `on=` counts as covering everything,
  so sparse observations need their set or point cloud.
