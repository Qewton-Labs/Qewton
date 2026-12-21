# Learning from data: status

`eq.learn(inputs, outputs, problem=None, on=None, noisy=False, fixed=None)`; example in `notebooks/learning_from_data.ipynb`.

## Possible now

- Learning from data alone, or next to the equations that are known (`problem=`).
- Data as tensors of any computing backend (numpy, torch), lists of them (sizes may differ), lazily loading sequences (memory maps, h5py/zarr datasets, torch Datasets of tensors), or one file per sample (`eq.Samples.from_files`).
- Only shapes and sizes are read, at most 16 samples of a sequence without shapes, so data larger than memory works.
- Layouts: one value, a grid or points per sample, one block per input coordinate (e.g. points in x at each time step), read in the order of the inputs; the analysis notes that for functions of several coordinates.
- Axes in any other order through a `DataConfiguration` (`FunctionData(value, config=...)`): `BatchAxes` first for data per instance, one `GeometryAxes` per input coordinate (or one over a product of them), `FeatureAxes` for the components anywhere. Checked against the function and its samples when the data is given; the samples are drawn in the order of the inputs. A discrete geometry in it places the values, and keeps the values of its coordinate (the times of a time grid: `layout.axes[t].values()`).
- Placing samples at the points of a discrete geometry (grid, mesh nodes, point cloud), through `on=` or the sets of the equations.
- Data of any function as `FunctionData(value, on, noisy, config)`, given with the task or later with `task.set_data`.
- Batch axes: varying functions whose configurations start with the same `BatchAxes` object share one axis (their instances pair up); different objects give separate axes. Data that depends on several, as u(x; a, f), varies along each, one entry per combination: `DataConfiguration(Bf, Ba, GeometryAxes(mesh))` for u_ji. Without configurations each varying function of `problem.task` has its own axis and the inputs of `learn` share `sample`. An instance is one index per batch axis (`Instances`, row-major), the basis for datasets that give every function at an index.
- Checks when data is given (a TaskError): as many instances along a batch axis in all data along it, two BatchAxes for one axis, readable shapes. The analysis checks the rest against the batch axes each unknown depends on (from the equations or the learned mapping): a missing axis, several axes without a configuration, a BatchAxes that matches no varying function's, and observations that depend on a parameter without values (a `Range`). A match with the geometry's points is checked there too.
- Features of the data layout for `qewton.problems.fingerprint` (samples, bytes, grids or points, fixed or placed points), which the approaches check, and measures of the values (`DataAnalysis`: POD and Fourier spectra, value ranges, noise, linearity, learning curve) on drawn samples, paired per instance.
- Data on a part of the boundary, placed by a `DataConfiguration` with the points of that part.

## Still open

- Sampling parameters instead of giving their values: a `Range` (or a geometry as a parameter domain, random fields) only says where the values lie; data that depends on it is an error until a sampler draws the values. A `Range` can become a `geometries` `Interval`, whose grid or random uniform sampler draws them.
- Observations at chosen combinations of batch indices (an index per observation) rather than at every one.
- The coordinates of points that change per sample: positions are known only from one fixed geometry, not per sample.
- A different geometry per sample: a varying set has a batch axis, but its data is not read against a mesh per instance. Boundary parts have no points of their own, so data on them is placed only through a configuration.
- Facts the shapes cannot tell: the output shape of a function that does not declare one (taken as scalar). Whether a grid is evenly spaced is read from its geometry (`data.grids.spacing`), and is unknown for a grid without one.
- Datasets that give several functions per index, e.g. (input, output) pairs: for now one sequence per function.
- Reading file formats and folder layouts: left to the user's loader.
- Approaches for FNO, POD, graph and transformer operators, regression and field encoders (`qewton.problems.fingerprint`; the old rules are listed in its README).
- Connecting the approaches to training in qewton: train/test split, normalization, the actual training loop.
