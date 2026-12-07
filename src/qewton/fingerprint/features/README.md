# Features, measures and conditions: a reference

This page is an overview of the fingerprint:

- **Features**: which class produces each group of features, and when it runs.
- **Measures**: how the built-in measures compute their features, and the
  classes they are built from, for writing a new one.
- **Conditions**: the conditions an approach states on features.

Every feature is listed and documented in [names.py](names.py), one enum per group:
its path, the kind of its value (`bool`, `int`, `float`, `category`, `categories`)
and, for categories, its choices. `FeatureName.catalog()` prints them all, and
`DataFeature.catalog()` one group. A feature that does not apply is absent; it is
not given a default. A condition on an absent feature is "not known" (see
[Conditions](#conditions)).

## Features

| Group | Enum in `names.py` | Produced by | Runs |
|---|---|---|---|
| `task.*` | `TaskFeature` | `TaskFeatures` (`task.py`) | always |
| `equations.*` | `EquationFeature` | `EquationFeatures` (`equations.py`) | if the task has equations |
| `geometry.*` | `GeometryFeature` | `GeometryFeatures` (`geometry.py`) | always |
| `data.*` | `DataFeature` | `DataLayoutFeatures` (`data.py`) | if the task has samples; shapes only |
| `values.*` | `ValueFeature` | `ValueRanges` | data analysis |
| `pod.*` | `PodFeature` | `PodSpectrum` | data analysis |
| `fourier.*` | `FourierFeature` | `FourierSpectrum` | data analysis |
| `noise.*` | `NoiseFeature` | `NoiseLevel` | data analysis |
| `correlation.*` | `CorrelationFeature` | `CorrelationLength` | data analysis |
| `manifold.*` | `ManifoldFeature` | `IntrinsicDimension` | data analysis |
| `mapping.*` | `MappingFeature` | `Linearity`, `LearningCurve` | data analysis |
| `analysis.*` | `AnalysisFeature` | `AnalysisSummary` | data analysis, last |

`Fingerprint.of(task)` runs the extractors in `features/`. They read only the
task and the shapes of its data. In the data features, inputs are the varying
functions and outputs are the unknowns with data.

`Fingerprint.of(task, analysis=DataAnalysis())` also runs the measures, which read
the values of drawn samples. To run only some of them, use
`recommend(task, analysis=DataAnalysis(samples=200, measures=[...]))`. Each measure
is one module in `../measures/methods/`. A measure skips data it cannot read, and
`analysis.skipped` gives the reason.

The `inputs` and `outputs` features of a measure (`pod.inputs.modes`,
`pod.outputs.modes`, ...) appear only for a side that has a suitable function:

| Measure | Module | Runs on |
|---|---|---|
| `ValueRanges` | `ranges.py` | every function |
| `PodSpectrum` | `pod.py` | fields with the same points, ≥ 2 samples |
| `FourierSpectrum` | `fourier.py` | fields on a grid of one size |
| `NoiseLevel` | `noise.py` | fields on a grid, ≥ 2 points along an axis |
| `CorrelationLength` | `correlation.py` | fields with the same, known points, ≥ 5 samples |
| `IntrinsicDimension` | `manifold.py` | functions with the same points, ≥ 10 samples |
| `Linearity`, `LearningCurve` | `mapping.py` | paired inputs and outputs with the same points, ≥ 10 instances |

What the numbers mean, and the constants behind them (all class attributes, so a
subclass can change them):

| Feature | Measured as | Constants |
|---|---|---|
| `values.constant` | standard deviation over samples ≤ round-off of the largest value | `ValueRanges.LEAST = 2`, `Calculator.ROUND_OFF = 1e-12` |
| `values.scale_ratio` | largest over smallest standard deviation of a varying component | |
| `pod.<side>.modes` | principal components for `LEVEL` of the variance (SVD of the Gram matrix of the centered samples) | `SidedMeasure.LEVEL = 0.99` |
| `pod.<side>.rank_share` | modes / min(samples − 1, values per sample); near 0 means low rank | |
| `pod.<side>.resolved` | at least `SAMPLES_PER_MODE` samples per mode | `PodSpectrum.SAMPLES_PER_MODE = 2` |
| `fourier.<side>.modes` | wavenumbers per grid axis for `LEVEL` of the energy, largest over axes | `SidedMeasure.LEVEL` |
| `fourier.<side>.mode_share` | modes / (N // 2 + 1) | |
| `fourier.<side>.tail` | share of energy above `TAIL_FROM` of the highest wavenumber | `AxisSpectrum.TAIL_FROM = 1/2` |
| `fourier.<side>.periodic` | jump across the grid's ends ≤ `JUMP_STEPS` mean steps | `FourierSpectrum.JUMP_STEPS = 3`, `.PERIODIC_POINTS = 3` |
| `fourier.<side>.decay` | p of E ~ k^-p, fitted on the windowed spectrum between `FIT_FROM` and `FIT_TO` of the highest wavenumber; about 2 for jumps, 4 for kinks; absent if the spectrum falls to round-off | `AxisSpectrum.FIT_FROM = 1/8`, `.FIT_TO = 1/2`, `.FIT_POINTS = 3`, `.FLOOR = 1e-10`, `GridSpectra.WINDOW_POWER = 4` |
| `fourier.<side>.regularity` | `Regularity.of(decay)`: rough below 1, jumps below 3, kinks below 5, else smooth | `Regularity.<member>.below` |
| `noise.<side>.level` | smallest bound from differences of order 1 to `ORDERS`, over the field's standard deviation | `NoiseLevel.ORDERS = 4` |
| `correlation.<side>.length` | distance where the correlation of two points falls below 1/e, with the longest side of the points scaled to 1; 1 if it does not fall that far | `CorrelationLength.POINTS = 400`, `.BINS = 20`, `.LEAST = 5`, `.FALLS_TO = 1/e`, `SampledFunction.EXTENT = 1` |
| `correlation.<side>.resolution` | points per correlation length along a line; below about 4 the structure is not resolved | |
| `manifold.<side>.dimension` | TwoNN estimate from the ratio of the distances to the second and first nearest sample | `IntrinsicDimension.LEAST = 10`, `.DISTINCT = 3` |
| `manifold.<side>.curved` | principal components for `LEVEL` > `flat_modes(d)` = 2d + 1 | |
| `mapping.linear_score` | held-out R² of ridge regression with a linear kernel | `PairedMeasure.LEAST = 10`, `KernelRidge.RIDGES`, `.FOLDS = 5` |
| `mapping.kernel_score` | the same with a Gaussian kernel | |
| `mapping.gain` | score of the better kernel with all training samples minus with `PART` of them | `LearningCurve.PART = 0.5`, `.KERNELS` |

## Building blocks of measures

These classes are for writing a new measure or for reading values directly. They
are all exported from `qewton.fingerprint`.

### Measure base classes (`measures/measure.py`, `measures/methods/`)

| Class | Implement | Gives |
|---|---|---|
| `Measure` | `produces`, `measure(values)`, optionally `skip(values)` | `feature(name, value, why)`; `rounded(x)` to `DIGITS` significant digits; `share(x)` to `DIGITS` decimals; `named(functions)`; `each({function: value})`; `summarized(name, {function: value}, pick=max, shown=None)` |
| `SidedMeasure[Names]` | `SIDES = {Side.INPUTS: names, Side.OUTPUTS: names}`, `fields(values, side)`, `requirement()`, `measure_side(values, fields, names)` | runs once per side that has fields; `skip` from `requirement`; `pod_modes(calc, function)` for `LEVEL` of the variance |
| `PairedMeasure` | `produces`, `measure(values)` | skipped unless inputs and outputs pair up, have the same points and `LEAST` instances; `regression(values, kernel) -> KernelRidge` |

Defining a subclass registers it. `DataAnalysis()` then runs it, and
`DataAnalysis(measures=[...])` runs only the ones listed.

### The drawn samples (`measures/values.py`)

**`SampledValues`**: what a measure receives.

- `functions`, `side(Side.INPUTS)`
- `select(side=None, *, fields, stacked, grid, placed, least)`: the finite functions that match.
- `calc`: the `Calculator` of the backend.
- `count`: the samples the measures use.
- `pairing` and `unpaired`: whether, and why not, inputs and outputs pair up.
- `seed`

**`SampledFunction`**: one function's drawn samples.

- `name`, `side`, `layout`, `count`, `components`
- `tensors`: one per sample, shaped `(*points, components)`.
- `stacked`: `(samples, *points, components)`, or None if the points differ between samples.
- `flat`: `(all points, components)`.
- `field`, `grid`, `grid_axes`, `finite`, `placed`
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
| `rows(x)`, `centered(x, axis=0)`, `scaled_rows([x, ...])` | one row per sample; minus the mean; several functions side by side at unit variance |
| `gram(a, b)`, `squared_distances(gram)` | inner products of rows; squared distances from them |
| `pod_shares(x)` | variance share of each principal component, largest first |
| `needed(shares, level)` | leading shares that sum to `level` |
| `above_round_off(values)` | which of the values exceed `ROUND_OFF` of the largest |

Kernel ridge regression:

- `LinearKernel()` and `GaussianKernel()` turn a Gram matrix into a kernel
  (`kernel.of(calc, gram)`). A new kernel subclasses `Kernel`.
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
- **`AxisSpectrum`** holds `shares` at |k| = 0, ..., N // 2 and gives:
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
- **`condition.check(fingerprint)`** returns a `Check` with `holds`, `reason`,
  `evidence` (−1 to +1) and `known`.

```python
from qewton.fingerprint import (
    AtLeast, CorrelationFeature, DataFeature, FourierFeature, Higher, Is, Lower,
    ManifoldFeature, MappingFeature, Regularity,
)
from qewton.equations.model.axes import GridSpacing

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
- `Condition`: implement `check(fingerprint)`.
