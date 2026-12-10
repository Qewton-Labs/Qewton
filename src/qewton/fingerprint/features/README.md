# Features, measures and conditions: a reference

This page is an overview of the fingerprint:

- **Features**: which class produces each group of features, and when it runs.
- **Measures**: how the built-in measures compute their features, and the
  classes they are built from, for writing a new one.
- **Conditions**: the conditions an approach states on features.

Every feature is listed and documented in one enum per group: those of the
extractors in [names.py](names.py), those of the measures in their measure modules
(`PodFeature` in `../measures/methods/pod.py`, ...). Each member gives its path, the
kind of its value (`bool`, `int`, `float`, `category`, `categories`) and, for
categories, its choices. `FeatureName.catalog()` prints them all, and
`DataFeature.catalog()` one group. A feature that does not apply is absent; it is
not given a default. A condition on an absent feature is "not known" (see
[Conditions](#conditions)).

## Features

| Group | Enum | Produced by | Runs |
|---|---|---|---|
| `task.*` | `TaskFeature` | `TaskFeatures` (`task.py`) | always |
| `equations.*` | `EquationFeature` | `EquationFeatures` (`equations.py`) | if the task has equations that can be classified |
| `geometry.*` | `GeometryFeature` | `GeometryFeatures` (`geometry.py`) | always |
| `data.*` | `DataFeature` | `DataLayoutFeatures` (`data.py`) | if the task has samples; shapes only |
| `values.*` | `ValueFeature` (`ranges.py`) | `ValueRanges` | data analysis |
| `pod.*` | `PodFeature` | `PodSpectrum` | data analysis |
| `fourier.*` | `FourierFeature` | `FourierSpectrum` | data analysis |
| `noise.*` | `NoiseFeature` | `NoiseLevel` | data analysis |
| `correlation.*` | `CorrelationFeature` | `CorrelationLength` | data analysis |
| `manifold.*` | `ManifoldFeature` | `IntrinsicDimension` | data analysis |
| `mapping.*` | `MappingFeature` | `Linearity`, `LearningCurve` | data analysis |
| `analysis.*` | `AnalysisFeature` (`measures/analysis.py`) | `AnalysisSummary` | data analysis, last |

`Fingerprint.of(task)` runs the extractors in `features/`. They read only the
task and the shapes of its data. In the data features, inputs are the varying
functions and outputs are the unknowns with data.

`Fingerprint.of(task, analysis=DataAnalysis())` also runs the measures, which read
the values of drawn samples. To run only some of them, use
`recommend(task, analysis=DataAnalysis(samples=200, measures=[...]))`. Each measure
is one module in `../measures/methods/`. A measure skips data it cannot read, and
`analysis.skipped` gives the reason: a measure that cannot run at all, and a
function a measure that ran did not read.

A measure reads the functions with finite values that have its `NEEDS` (members of
`SampleNeed`) and `LEAST` drawn samples or more (see `Requirement`). The `inputs` and
`outputs` features of a measure (`pod.inputs.modes`, `pod.outputs.modes`, ...)
appear only for a side that has such a function:

| Measure | Module | `NEEDS` | `LEAST` |
|---|---|---|---|
| `ValueRanges` | `ranges.py` | every function; `values.constant` only those with `FIXED` | `ValueRanges.LEAST` (2) for `values.constant` |
| `PodSpectrum` | `pod.py` | `FIELD`, `FIXED` | `PodSpectrum.LEAST` (2) |
| `FourierSpectrum` | `fourier.py` | `GRID` | |
| `NoiseLevel` | `noise.py` | `GRID`, `NEIGHBOURS` | |
| `CorrelationLength` | `correlation.py` | `FIELD`, `FIXED`, `POSITIONS_KNOWN` | `CorrelationLength.LEAST` (5) |
| `IntrinsicDimension` | `manifold.py` | `FIXED` | `IntrinsicDimension.LEAST` (10) |
| `Linearity`, `LearningCurve` | `mapping.py` | paired inputs and outputs, every one `FIXED` | `PairedMeasure.LEAST` (10) instances |

What the numbers mean, and the constants behind them (all class attributes, so a
subclass can change them):

| Feature | Measured as | Constants |
|---|---|---|
| `values.constant` | standard deviation over samples ≤ round-off of the largest value | `ValueRanges.LEAST` (2), `Calculator.ROUND_OFF` (1e-12) |
| `values.scale_ratio` | largest over smallest standard deviation of a varying component | |
| `pod.<side>.modes` | principal components for `LEVEL` of the variance (`PodShares`: SVD of the Gram matrix of the centered samples) | `SidedMeasure.LEVEL` (0.99) |
| `pod.<side>.rank_share` | modes / min(samples − 1, values per sample); near 0 means low rank | |
| `pod.<side>.resolved` | at least `SAMPLES_PER_MODE` samples per mode | `PodSpectrum.SAMPLES_PER_MODE` (2) |
| `fourier.<side>.modes` | wavenumbers per grid axis for `LEVEL` of the energy, largest over axes | `SidedMeasure.LEVEL` |
| `fourier.<side>.mode_share` | modes / (N // 2 + 1) | |
| `fourier.<side>.tail` | share of energy above `TAIL_FROM` of the highest wavenumber | `AxisSpectrum.TAIL_FROM` (1/2) |
| `fourier.<side>.periodic` | jump across the grid's ends ≤ `JUMP_STEPS` mean steps, along axes of `PERIODIC_POINTS` or more | `FourierSpectrum.JUMP_STEPS` (3), `.PERIODIC_POINTS` (3) |
| `fourier.<side>.decay` | p of E ~ k^-p, fitted on the windowed spectrum between `FIT_FROM` and `FIT_TO` of the highest wavenumber; about 2 for jumps, 4 for kinks; absent if the spectrum falls below `FLOOR` there | `AxisSpectrum.FIT_FROM` (1/8), `.FIT_TO` (1/2), `.FIT_POINTS` (3), `.FLOOR` (1e-10), `GridSpectra.WINDOW_POWER` (4) |
| `fourier.<side>.regularity` | `Regularity.of(decay)`: rough, jumps, kinks or smooth, by the bound each member's decay stays under | `Regularity.<member>.below` |
| `noise.<side>.level` | smallest bound from differences of order 1 to `ORDERS`, over the field's standard deviation | `NoiseLevel.ORDERS` (4) |
| `correlation.<side>.length` | distance where the correlation of two points falls below `FALLS_TO`, with the longest side of the points scaled to `EXTENT`; `EXTENT` if it does not fall that far | `CorrelationLength.POINTS` (400), `.BINS` (20), `.FALLS_TO` (1/e), `SampledFunction.EXTENT` (1) |
| `correlation.<side>.resolution` | points per correlation length along a line; below about 4 the structure is not resolved | |
| `manifold.<side>.dimension` | TwoNN estimate from the ratio of the distances to the second and first nearest sample | `IntrinsicDimension.DISTINCT` (3) |
| `manifold.<side>.curved` | principal components for `LEVEL` > `flat_modes(d)` = 2d + 1 | `SidedMeasure.LEVEL` |
| `mapping.linear_score` | held-out R² of ridge regression with a linear kernel | `KernelRidge.RIDGES`, `.FOLDS` (5) |
| `mapping.kernel_score` | the same with a Gaussian kernel | |
| `mapping.gain` | score of the better kernel with all training samples minus with `PART` of them | `LearningCurve.PART` (0.5), `.KERNELS` |

## Building blocks of measures

These classes are for writing a new measure or for reading values directly. They
are all exported from `qewton.fingerprint`.

### Measure base classes (`measures/measure.py`, `measures/methods/`)

| Class | Implement | Gives |
|---|---|---|
| `Measure` | `produces`, `measure(values)`, optionally `NEEDS`, `LEAST` and `skip(values)` | `requirement` from `NEEDS` and `LEAST`; `skipped`, the functions it did not read; `feature(name, value, why)`; `rounded(x)` to `DIGITS` significant digits; `share(x)` to `DIGITS` decimals; `named(functions)`; `each({function: value})`; `summarized(name, {function: value}, pick=max, shown=None)` |
| `SidedMeasure[Names]` | `SIDES = {Side.INPUTS: names, Side.OUTPUTS: names}`, `NEEDS`, `LEAST`, `measure_side(values, functions, names)` | runs once per side on the `functions(values, side)` that meet its `requirement`, and lists the others in `skipped`; skipped if no side has one |
| `PairedMeasure` | `produces`, `measure(values)` | skipped unless inputs and outputs pair up and every function meets its `requirement` on the drawn instances; `regression(values, kernel) -> KernelRidge` |

**`Requirement(needs, least)`**: what a function needs for a measure to read it:
finite values, each `SampleNeed` (`FIELD`, `FIXED`, `GRID`, `NEIGHBOURS`,
`POSITIONS_KNOWN`) and `least` drawn samples.

- `met_by(function, count=None)`, `missing(function, count=None)`: whether it
  does, and what it lacks; `count` replaces the function's drawn samples, as for
  the drawn instances of a paired measure.
- `shortfalls(functions, count=None)`: a `Skipped` (names and reason) per group of
  functions that lack the same.
- `reason(functions, count=None)`: those as text, None if every function meets it.

Defining a subclass registers it. `DataAnalysis()` then runs it, and
`DataAnalysis(measures=[...])` runs only the ones listed.

### The drawn samples (`measures/values.py`)

**`SampledValues`**: what a measure receives.

- `functions`, `side(Side.INPUTS)`
- `select(requirement=Requirement(), side=None)`: the functions on `side` that meet the requirement, by default the finite ones.
- `calc`: the `Calculator` of the backend.
- `count`: the samples the measures use.
- `pairing` and `unpaired`: whether, and why not, inputs and outputs pair up.
- `seed`

**`SampledFunction`**: one function's drawn samples.

- `name`, `side`, `layout`, `count`, `components`
- `tensors`: one per sample, shaped `(*points, components)`.
- `stacked`: `(samples, *points, components)`, or None if the points differ between samples.
- `fixed`: whether the drawn samples have the same points, so `stacked` holds them.
- `flat`: `(all points, components)`.
- `field`, `grid`, `grid_axes`, `grid_shape`, `finite`, `positions_known`
- `coordinates`: the scaled points of each coordinate.
- `positions(indices)`: positions of flat point indices, the longest side scaled to `EXTENT`.

**`Pairing`**

- `axes` and `instances`: the drawn index per batch axis.
- `count`
- `rows_of(function)`: the row of that function's drawn sample at each instance.

### Computations (`measures/compute.py`)

`Calculator(backend)` runs on the backend's tensors and returns only small results
to numpy:

| Method | Does |
|---|---|
| `number(t)`, `array(t)` | a tensor as a float, or as a numpy array |
| `constant(array, like)`, `identity(n, like)` | tensors on the device of `like` |
| `take(x, rows)`, `block(x, rows, cols)` | index along the first axis, or a sub-matrix |
| `rows(x)`, `centered(x, axis=0)` | one row per sample; minus the mean |
| `gram(a, b)`, `squared_distances(gram)` | inner products of rows; squared distances from them |
| `pairwise_squared(rows)` | squared distances between the rows of a matrix, as numpy |
| `above_round_off(values)` | which of the values exceed `ROUND_OFF` of the largest |

A **`Spectrum`** holds the `shares` of a total over modes in order; `modes(level)` is
the number of leading modes that hold `level` of it. `PodShares.of(calc, samples)`
is the variance share of each principal component of samples, largest first;
`AxisSpectrum` the energy share of each wavenumber along a grid axis.

### Kernel ridge regression (`measures/methods/regression.py`)

- `LinearKernel()` and `GaussianKernel()` turn a Gram matrix into a kernel
  (`kernel.of(calc, gram)`). A new kernel subclasses `Kernel`.
- `KernelRidge.between(calc, inputs, outputs, kernel, seed)`: the fit from the
  samples of the inputs to those of the outputs, each function at unit variance
  (`scaled_rows`).
- `KernelRidge(calc, kernel_matrix, targets, folds)` holds a fit:
  - `KernelRidge.split(count, seed)`: up to `FOLDS` (train, test) splits; each sample is held out once.
  - `errors(share=1.0)`: held-out squared error and the baseline of predicting the
    mean, with the best of `RIDGES`, each fold trained on the first `share` of its
    training samples.
  - `explained(share=1.0)`: the held-out R², 0 if no better than the mean.
  - `KernelRidge.score(error, baseline)`: R² from those two numbers.
  - `described`: "5 folds of 100 samples".

```python
values = DataAnalysis(samples=200).draw(AnalysisContext(task))
ridge = PairedMeasure.regression(values, GaussianKernel())
ridge.explained(), ridge.explained(0.5)
```

### Spectra and correlations

- **`GridSpectra(calc).of(function, window=False)`**: one `AxisSpectrum` per grid
  axis. `GridSpectra.window(shape, axes)` is the sin^`WINDOW_POWER` window.
- **`AxisSpectrum`**, a `Spectrum`, holds `shares` at |k| = 0, ..., N // 2 and gives:
  - `wavenumbers`, `highest`
  - `modes(level)`, `mode_share(level)`
  - `tail()`
  - `decay()`: p of k^-p, or None.
- **`Correlogram.of(distances, correlation, bins)`**: the mean correlation by
  distance. `falls(level, extent)` gives the distance where it drops below `level`.
- **`IntrinsicDimension.dimension(calc, samples)`**: the TwoNN estimate for any
  stacked samples. `IntrinsicDimension.flat_modes(d)` is the curvature bound.

## Conditions

Approaches state `requires` (all must hold) and `prefers` (scored) as conditions
on features (`approaches/conditions.py`):

| Condition | Feature kinds | Holds if |
|---|---|---|
| `Is(feature, value)` | all but `categories` | the value equals `value` (enums can be used directly) |
| `Has(feature)` | all | the value is true, nonzero or not empty |
| `AtLeast(feature, bound)`, `AtMost(feature, bound)` | `int`, `float` | value ≥ `bound`, or ≤ `bound` |
| `OneOf(feature, (a, b, ...))` | all but `categories` | the value is one of them |
| `Includes(feature, category)`, `Excludes(feature, category)` | `categories` | the set holds `category`, or does not |
| `Lower(feature, good=, bad=)`, `Higher(feature, good=, bad=)` | `int`, `float` | graded: evidence +1 at `good` or beyond, −1 at `bad` or beyond, linear in between (in the logarithm if `good` and `bad` are positive and 10× apart, or as `log=` says); holds if the evidence is positive |
| `a & b`, `a \| b`, `~a` | — | `AllOf` (evidence is the weakest), `AnyOf` (the strongest), `Not` (the opposite) |
| `When(condition, applies)` | — | `condition` where `applies` holds; elsewhere no evidence, as for an unknown feature |

- **Checked when made.** A condition that does not fit its feature raises at once.
  For example, `AtLeast` on a bool feature raises a TypeError, and a category that
  is not among the feature's choices raises a ValueError.
- **Weights.** `weight=` (default 1) scales what a preference adds to the score.
  The weight of a combination is set on the combination, e.g.
  `AllOf((a, b), weight=2)`.
- **Unknown features.** A feature the fingerprint does not have fails the
  condition with "not known" and gives evidence 0. This happens when the measure
  did not run or the data does not apply. `AllOf` fails if any known part fails;
  `AnyOf` holds if any part holds.
- **`condition.check(fingerprint)`** returns a `Check` with its `outcome`
  (`Outcome.HOLDS`, `FAILS` or `UNKNOWN`), `reason` and `evidence` (−1 to +1);
  `holds` and `known` read the outcome.

```python
from qewton.fingerprint import (
    AtLeast, CorrelationFeature, DataFeature, FourierFeature, Higher, Is, Lower,
    ManifoldFeature, MappingFeature, Regularity,
)
from qewton.equations import GridSpacing

Is(DataFeature.GRIDS_SPACING, GridSpacing.EVEN)
Is(FourierFeature.OUTPUTS_REGULARITY, Regularity.SMOOTH, weight=2)
~Is(FourierFeature.INPUTS_REGULARITY, Regularity.ROUGH)
Lower(FourierFeature.OUTPUTS_MODE_SHARE, good=0.1, bad=0.6)
Higher(CorrelationFeature.OUTPUTS_RESOLUTION, good=8, bad=2)
Is(ManifoldFeature.OUTPUTS_CURVED, False) | Higher(MappingFeature.LINEAR_SCORE, good=0.9, bad=0.3)
AtLeast(DataFeature.SAMPLES, 100)
```

A new kind of condition subclasses one of these:

- `FeatureCondition`: implement `test(value)` and `describe()`, and set `kinds`
  (and `values()` for checked choices).
- `Graded`: set `lower`.
- `Combination`: implement `check(fingerprint)` from the checks of `conditions`.
- `Condition`: implement `check(fingerprint)`.
