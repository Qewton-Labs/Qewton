# Data Submodule

Integrates data sources and point samplers into the graph. It provides a standardized way to load and batch data as a source in the computation graph, ensuring that the data is correctly configured and compatible with the model's expectations.

## Key Components
- **`DataNode`**: A specialized `Node` that serves as a source of data in the graph. It can wrap various data sources, such as files, in-memory arrays, or synthetic data generators.
- **`DataSet`**: Samples of data. `ArrayLikeDataSet` holds arrays of any backend, `HDF5DataSet` and `GridDataSet` read or arrange them. For data of another form, write a subclass (see below).
- **`DataLoader`**: A specialized `Node` that loads from a dataset. It handles batching, shuffling, and feeding data into the input ports of subsequent nodes.
- **`PointSampler`**: A node that generates points based on a specified `Geometry` and sampling strategy (e.g., uniform). This is particularly useful for physics-informed models that require collocation points. Samplers can be multiplied (`sampler_a * sampler_b`) to a `ProductSampler`, whose output combines every point of one factor with every point of the other and keeps the geometry axes of both. For visualization, samplers can be switched to mesh mode (`discretization_mode`), where they output mesh vertices of their geometry, or be given a fixed reference geometry (`active_discretization_mode`), whose points they output instead of sampling.

## Data of your own
New data is a new `DataSet`, not a new node. It says what it holds and how to take samples of it: `data_configs`, `__len__` and `get_batch(indices)`. Its docstring has an example. If samples can not share a batch with all others (e.g. each lies on one of several meshes), `groups` gives the group of every sample, and a batch holds one group. A data object without axes, e.g. `DataConfiguration(dtype=Mesh)`, is given once per batch, on a port of its own.

`DataLoader(data_set, batch_size=16)` does the rest: splits, order, the part of each rank, and bringing the next batch to the device while a step runs. To put batches together in another way (e.g. as many samples of each class, or easy samples first), derive from `DataLoader` and override `epoch_batches`: it gets the samples of a phase and returns those of each batch. Its docstring has an example.

A source that makes its samples instead of taking them from data (e.g. noise) is a new `DataNode`: it declares its outputs and `samples(n)` makes `n` samples. Its docstring has an example. A new way to sample a geometry is a `PointSampler` with `sample_points(n)`.

## Goals
1. **Interface**: Treat external data sources consistently, regardless of whether they originate from files or geometries.
2. **Graph**: Enable data loading to be a first-class citizen in the DAG, allowing for end-to-end pipelines from raw files to optimized models.
3. **Metadata**: Ensure that the `DataConfiguration` (axes types, semantic meaning) is correctly associated with data from the moment it is loaded.

In a run over several devices every source provides the part of the samples of its rank (graphs README, "Running").

See [REQUIREMENTS.md](REQUIREMENTS.md) for requirements and [DECISIONS.md](DECISIONS.md) for design decisions.
