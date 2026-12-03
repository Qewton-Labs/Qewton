# Fingerprint Submodule

The `fingerprint` module recommends how to solve a task. It describes the task by a
**fingerprint**, a record of named features of its equations, geometry and data. It
then proposes **approaches** (FNO, PCA-Net, PINN, FEM, ...), each with a
**configuration** of hyperparameters that fits the task and the available hardware.
Every proposal states the features and rules it was derived from.

Status: F1 is implemented (`features/`: `Feature`, `Fingerprint`, `FeatureExtractor`
and the extractors for task, equations, geometry and data layout). The rest is planned.

```python
from qewton.fingerprint import Fingerprint

fingerprint = Fingerprint.of(task)     # a Task or an AnalysisContext
print(fingerprint)                     # one line per feature, with its reason
fingerprint["data.points.fixed"]       # the value of one feature
Fingerprint.from_json(fingerprint.to_json()) == fingerprint
```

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

All extension points are classes. Defining a subclass registers it, as with
`Rule` in `qewton.equations.analysis.suggestions`.

### Feature and Fingerprint

```python
class Feature:            # name, value, kind (bool, int, float, category, categories),
                          # why, extractor
class Fingerprint:        # the features of one task, by name; versioned; to and from JSON
```

### FeatureExtractor

One subclass per group of features. It declares its group, the names it produces
within the group, and what it needs (`Needs`: classifiable equations, samples); it is
skipped when an input is missing. A subclass of a registered extractor replaces it,
so a built-in group is extended by subclassing it.

```python
class SpectrumFeatures(FeatureExtractor):
    group = "spectrum"
    produces = ("decay", "cutoff_99")
    needs = (Needs.SAMPLES,)

    def extract(self, source: FingerprintSource) -> Iterator[Feature]:
        yield self.feature("decay", 2.5, "spectral energy decays like k^-2.5")
```

A new kind of input is a new `Needs` member naming a `FingerprintSource` property.

### Approach

One subclass per method. It names the qewton component that implements it, lists its
hard requirements and soft preferences as conditions on features, and names its
configuration class.

```python
class PcaNetApproach(Approach):
    family = Family.OPERATOR_LEARNING
    model = PCANet                       # qewton.algorithms.dl_models.pca_net
    config = PcaNetConfig
    requires = (Has("data.outputs.field"), Is("data.points.fixed"))
    prefers = (Below("data.samples", 1000), Below("data.pod.modes_99", 50))
```

Conditions are small classes (`Has`, `Is`, `Below`, `Above`, `OneOf`, `AllOf`, ...),
each able to say why it holds or fails.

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

Implemented (F1), one extractor per group:

- `task.*`: kind, equations, time_dependent, unknowns, varying, varying_sets,
  observed, training_modes;
- `equations.*`: constraints, pde_types, blocks, coupled, linear, space_order,
  time_order, nonlocal, inequalities, conditions, condition_kinds,
  conditions_missing, function_spaces, batch_modes;
- `geometry.*`: dim, domains, boundary_parts, subdomains, interfaces, periodic,
  discretizations, points.max, varies;
- `data.*`: samples, bytes, in_memory, shapes_complete, inputs.discretizations,
  inputs.field, outputs.discretizations, outputs.field, points.fixed, points.placed,
  points.min, points.max.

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
and all suggestions move here; `equations` keeps the classification they are read
from.

## Order of work

| # | Content | Done when |
|---|---|---|
| F1 | `Feature`, `Fingerprint`, `FeatureExtractor`; extractors for task, equations, geometry and data layout | the fingerprint of every equations fixture serializes to JSON and back |
| F2 | `Approach`, conditions, `HeuristicRecommender`; the current suggestion rules as approaches | the current suggestions come out as proposals, with the same reasons |
| F3 | `Config`, `ConfigRule` with `HyperParameter` values; configs for PCA-Net, FNO, DeepONet | a proposal's config builds the model and runs one batch |
| F4 | Measures on samples: POD and Fourier spectra, value ranges, noise, linearity, correlation length, smoothness, data sufficiency | features from dummy data with known properties come out as expected; too little data is reported |
| F5 | `Resources`, memory estimates, fitting | proposals respect a given memory limit |
| F6 | Building graphs for data-driven approaches; passing configs to a `Tuner` | a PCA-Net trains end to end from `eq.learn` |
| F7 | PINN and FEM approaches, after the lowering in the coupling plan | a Poisson PINN and a Poisson FEM solve from their proposals |
| F8 | `KnowledgeBase` | a stored run is proposed again for a similar fingerprint |
