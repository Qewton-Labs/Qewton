# Fingerprint: Design Decisions

## Package

### A rewrite of `qewton.fingerprint` on `qewton.problems.equations`
The old package (5.4k lines) kept a layer of its own between the task and the
features: a source object around an analysis snapshot, an enum of lambdas saying
what each extractor needs, and layout classes for the data. The new analyses and
the bound data configurations of `qewton.problems.equations` already say all of it, so the
rewrite keeps the features, the measures, the conditions and the approaches, and
drops that layer. Function spaces go with the weak form; configs, resources and
a knowledge base of approaches come later.

## Features

### Flat, typed features, each with its reason
A fingerprint is a list of named values that can be printed, compared, stored as
JSON and read by conditions without knowing the task. Each value has one of five
kinds, stored as a plain Python type (a set of categories as a sorted tuple of
strings), and a reason that names what holds: the unknowns, the equations by
number, the gaps. Enum members are stored by their value, so the fingerprint does
not depend on the classes that made it.

### A feature that does not apply is absent
A default would read as a fact: `data.samples = 0` for a task without array data,
or `pod.outputs.modes = 0` for data that was never measured. An absent feature
makes every condition on it not known, which gives no evidence.

### Feature names are documented enum members
A `FeatureName` member declares the path, kind, description and choices of one
feature in one place; the catalog prints them. The descriptions are plain text:
the old descriptions were filled in from the constants of whichever extractor
registered last. An extractor declares the names it produces, and registering a
second extractor of one name raises, across the families of extractors and
measures alike, so each feature has one source.

## Extractors

### Extractors project the report
The extractors only read `task.report`, the roles of the task and the bound data
layouts; every analysis lives in `qewton.problems.equations`. A question the
fingerprint needs answered, such as what an open unknown depends on, is fixed
there, so the report and the fingerprint never disagree.

### Direction and batch kind instead of `TaskKind`
The old `TaskKind` mixed which way a task runs with what varies over its
instances (`LEARNED_MAPPING` next to `FORWARD`). `task.direction` (forward,
inverse, data driven, underdetermined) and `task.batch_kind` (single, parameter
study, operator learning) are read from `TaskKindAnalysis` apart. A forward solve
with observations stays forward: the equations determine the unknowns, and the
observations come on top.

### The data layout is read, not analysed
The bound configuration of each array data says where its values sit: its
`GeometryAxes` carry a discrete geometry, whose `Structure` says grid, mesh or
points. Without a geometry, as many axes as the coordinate has dimensions are a
grid of array indices, and one axis for a coordinate of several dimensions holds
points at unknown positions. `DataLayout` reads this; there is no analysis of the
data layout.

### Inputs and outputs are sides of the task
The data features and the measures look at the varying given functions with array
data (inputs) and the unknowns with array observations (outputs). This replaces
the old sample layouts of a learned mapping, and works the same for a task with
equations and one learned from data alone.

## Measures

### Measures run only in a measurement
`Measure` is an `Extractor` with a registry of its own, so `Fingerprint.of(task)`
never reads values; `Fingerprint.of(task, Measurement())` does. A measurement is
named so, not an analysis, to keep it apart from the analyses of
`qewton.problems.equations`.

### Values are read through `Samples`
Each kind of samples gives one sample by index (`Samples.sample`), so lazy samples
and files are read one drawn sample at a time and no new data container is
needed. A drawn sample is a tensor `(points..., components)` of the backend of
the data, its point axes in the order of the coordinates of the function, so data
stored as (x, t) or (t, x) is measured alike. Only results of one value per sample
or per wavenumber are read back.

### Each function reads the instances of its own batch axes
Inputs and outputs pair up when the outputs vary over every batch axes of the
inputs. A drawn instance is an index over the batch axes of the outputs; each
function takes the indices of its own axes, so an input a_i pairs with the
outputs u_ij. The instances are drawn over the batch axes in the order of the
task, so the order in which one data stores them changes neither the draw nor
the pairing. A function on other batch axes is measured unpaired, with the
reason.

### The measures are ported, their numerics unchanged
The eight measures and their thresholds come from the old package. The changes
are in how they are written: a `SidedMeasure` finds the feature of a side by its
member name (`INPUTS_MODES`, `OUTPUTS_MODES`) instead of a dataclass of names per
side, and what a measure needs of a function is a `Requirement` of `SampleNeed`s,
which names what it skipped and why.

## Approaches

### Conditions are checked against their feature when made
A condition on a feature of the wrong kind, or a category outside its choices,
raises when the approach is defined, not when it is assessed. Requirements hold
or not; preferences may be graded and weighted, so an approach is ruled out for
a reason and ranked by evidence.

### The built-in approaches read the new features
The old learned mapping becomes samples of a map: an operator-learning batch kind
with outputs observed as fields. A PINN prefers a single problem
(`BatchKind.SINGLE`); finite elements prefer varying inputs that enter no term
with an unknown (`BatchMode`), so one factorization serves every instance. FNO
excludes meshes as well as point clouds, as it needs grids. The weights are set by
hand, checked on the Poisson examples and the catalog of `qewton.problems.equations`.

## Examples

### Examples with exact data
The Poisson examples solve their batches exactly for the five-point Laplacian and
use a closed-form solution on the disk, so the measures see clean data and the
rankings test the approaches, not the data. They write the same `.npz` files as
before.
