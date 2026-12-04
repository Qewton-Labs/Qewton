# Learning from data: status

`eq.learn(inputs, outputs, problem=None, on=None, noisy=False, fixed=None)`; example in `notebooks/learning_from_data.ipynb`.

## Possible now

- Learning from data alone, or next to the equations that are known (`problem=`).
- Data as tensors of any computing backend (numpy, torch), lists of them (sizes may differ), lazily loading sequences (memory maps, h5py/zarr datasets, torch Datasets of tensors), or one file per sample (`eq.Samples.from_files`).
- Only shapes and sizes are read, at most 16 samples of a sequence without shapes, so data larger than memory works.
- Layouts: one value, a grid or points per sample, one block per input coordinate (e.g. points in x at each time step).
- Placing samples at the points of a discrete geometry (grid, mesh nodes, point cloud), through `on=` or the sets of the equations.
- Data of any function as `FunctionData(value, on, noisy)`, given with the task or later with `task.set_data`.
- Checks when data is given (a TaskError): one number of samples for all functions, readable shapes; a match with the geometry's points is checked by the analysis.
- Features of the data layout for `qewton.fingerprint` (samples, bytes, grids or points, fixed or placed points), which the approaches check.

## Still open

- Diagnostics from the values (step 3): singular value decay, linearity, needed resolution, noise level. `Samples.subsample` is there for them.
- The coordinates of points that change per sample: positions are known only from one fixed geometry, not per sample.
- A different geometry per sample (a varying set with a mesh per sample), and samples on boundary parts.
- Facts the shapes cannot tell: whether a grid is evenly spaced (FNO), and the output shape of a function that does not declare one (taken as scalar).
- Datasets that give several functions per index, e.g. (input, output) pairs: for now one sequence per function.
- Reading file formats and folder layouts: left to the user's loader.
- Approaches for FNO, POD, graph and transformer operators, regression and field encoders (`qewton.fingerprint`; the old rules are listed in its README).
- Connecting the approaches to training in qewton: train/test split, normalization, the actual training loop.
