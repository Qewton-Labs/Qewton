# Fingerprint

The fingerprint of a task: what it asks, its equations, its geometry and its data,
as a flat record of named features, and the approaches that fit it. The package
does three things:

1. **Fingerprint**: features of the task, each typed and with its reason, stored as
   JSON. They project what `task.report` and the data layouts of
   `qewton.problems.equations` say; the fingerprint analyses nothing itself.
2. **Measures**: features of the values of the array data (POD and Fourier
   spectra, noise, correlation length, intrinsic dimension, how linear the map
   from inputs to outputs is), on request, on a drawn subsample.
3. **Recommendation**: registered approaches state what they require and prefer as
   conditions on features, and are ranked with their reasons.

## Layers

Each layer uses only the ones above it; `qewton.problems.fingerprint` re-exports the
public names of all of them.

| Layer | Contents |
|---|---|
| `features` | `Feature` (name, value, `FeatureKind`, why); `FeatureName`, the enums of documented feature names; `Extractor`, the registered family of feature groups; `Fingerprint` |
| `extractors` | one module per group of features read from a task: `task`, `equations`, `geometry`, `data`; `DataLayout`, where the values of an array data sit, and `sides`, the inputs and outputs |
| `measures` | `Measurement`, which measures run on how many samples; `SampledValues`, the drawn samples as tensors of one backend; `Measure` and `SidedMeasure`; `Requirement`; `Calculator`; the built-in measures in `methods/` |
| `approaches` | `Condition`s on features; `Approach`, the registered family of approaches, and its `Assessment`; `recommend`; the built-in approaches |

`examples` holds the Poisson examples, tasks with data made to show what the
fingerprint tells apart.

## Usage

### A fingerprint

```python
fingerprint = Fingerprint.of(task)
fingerprint[TaskFeature.DIRECTION]          # "forward", also by path "task.direction"
fingerprint.feature(EquationFeature.PDE_TYPES).why   # "1: elliptic"
fingerprint.group("geometry")                # the features of one group
print(fingerprint)                           # name = value  (why), one per line
Fingerprint.from_json(fingerprint.to_json()) == fingerprint
```

Values are stored as the Python type of their kind: bool, int, float, a category
as a string, a set of categories as a sorted tuple of strings. Enum members compare
by their value, so `TaskFeature.DIRECTION` holds `Direction.FORWARD.value`.

`print(FeatureName.catalog())` lists every feature with its kind, description and
choices; `TaskFeature.catalog()` one group. The groups:

| Group | Read from |
|---|---|
| `task` | the roles of the task, `TaskKindAnalysis`, `BatchingAnalysis` |
| `equations` | linearity, orders, kinds, dependencies, coverage, batching and PDE types of the report |
| `geometry` | the sets of the problem and their discrete geometries |
| `data` | the bound configurations of the array data (`task.layouts`) |
| `measurement`, `values`, `pod`, `fourier`, `noise`, `correlation`, `manifold`, `mapping` | the measures, with a measurement only |

A feature that does not apply is absent rather than set to a default: a task
without array data has no `data.*` features, and `data.samples` is absent if the
number of instances is open.

### Inputs and outputs

The data features and the measures look at two sides of a task: the **inputs** are
the given functions with array data that vary over the instances, the **outputs**
the unknowns with array observations. `DataLayout` reads one array data from its
bound configuration: each `GeometryAxes` places the values at the points of a
discrete geometry (grid, mesh or points), or, without a geometry, at a grid of
array indices or at points of unknown positions.

### Measuring the data

```python
fingerprint = Fingerprint.of(task, Measurement())
Measurement(samples=200, measures=(PodSpectrum, FourierSpectrum), seed=1)
```

A measurement draws up to `samples` instances without replacement, reads each
drawn sample through the `Samples` of the data and runs every registered measure,
or those named, on the backend of the data. When inputs and outputs pair up, each
function reads the instances of its own batch axes, so an input a_i pairs with the
outputs u_ij. A measure declares what it needs of a function (a field, the same
points in every sample, a grid, neighbours, known positions, a least number of
samples). The `measurement.*` features say what was drawn, what ran and what was
skipped and why.

### A recommendation

```python
recommendation = recommend(task)                  # or a fingerprint
recommendation = recommend(task, Measurement())   # measure the data first
recommendation.best                               # the suitable approaches, best first
recommendation.of(PCANetApproach).score
print(recommendation)
```

```text
PCA Network (PCANet) [operator learning]: suitable, score +8.2 (5 of 5 preferences known)
   +3.0  pod.outputs.rank_share is 0.0404 (good at 0.05 or less, bad at 0.5 or more)
   +2.0  manifold.outputs.curved is False
   ...
FNO (FNO) [operator learning]: suitable, score +4.2 (7 of 7 preferences known)
   -1.0  manifold.outputs.curved is False, needs True
   ...
```

An approach is unsuitable if a requirement fails, and lists the failed ones. A
suitable approach is scored by its preferences: each adds its weight times its
evidence, from -1 (fails clearly) to +1 (holds clearly); a graded preference
(`Lower`, `Higher`) anything in between, and one on a feature that is not known
nothing ("?"). Approaches rank by fit, then by score.

The built-in approaches are finite elements, a PINN, a DeepONet from data, a
physics-informed DeepONet, PCA-Net and FNO. On the Poisson examples, finite
elements rank first on a forward solve, a PINN with observations, PCA-Net on
sources of a few modes and FNO on moving sources:

```python
examples = PoissonExamples()
recommend(examples.few_modes().task, Measurement()).best[0].approach   # PCANetApproach
```

## Extending

Each extension is a new class; nothing else changes.

- **Feature group**: a `FeatureName` enum of documented members
  (`"group.name", kind, description, choices`), and a subclass of `Extractor` with
  `produces` and `extract(task)`. The extractor reads anything public of the task
  and its report; the fingerprint lists the groups in the order of registration.
- **Measure**: a subclass of `Measure` with `produces`, `NEEDS` and `LEAST`, and
  `measure(values)`; a subclass of `SidedMeasure` implements `measure_side` for the
  inputs and outputs apart and names its features `INPUTS_X` and `OUTPUTS_X`.
- **Approach**: a subclass of `Approach` with `title`, `family`, `component`,
  `requires` and `prefers`. A subclass of a registered approach replaces it.
- **Condition**: a subclass of `FeatureCondition` implementing `test` and
  `describe` on the value of one feature, of `Graded` for a graded one, or of
  `Condition` implementing `check`.

## Limits

- The measures read only array data; data given as expressions or parameter
  domains is described by the data features alone.
- The weights of the built-in approaches are set by hand, from the Poisson
  examples and the catalog of the equations tests; they are not fitted.
- Configs, resources and a knowledge base of approaches are not part of the
  package yet.

The tests, in `tests/test_problems/test_fingerprint`, run every case of the catalog
of the equations tests through the extractors and `recommend`.

See [DECISIONS.md](DECISIONS.md) for design decisions.
