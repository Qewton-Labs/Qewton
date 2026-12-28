# Data: Design Decisions

## Reference comparisons evaluate the model at the reference points
When a model is compared to reference data (`active_discretization`), the
samplers output the reference geometry's own points instead of sampling or
meshing. The model is thus evaluated exactly where the reference has data,
and no interpolation error enters the comparison.

## Reference geometries are validated before use
Setting `PointSampler.active_discretization` checks the dimension, the
bounding-box overlap with the sampler's domain, and that all points lie
inside the domain. A mismatch (typically units or normalization, or a
different coordinate order) then fails with a clear error instead of
producing an error plot that looks like a bad model.

## The next batch is on its way while the step runs
Datasets are held in memory, so a batch is one gather along the first
axis; its cost is the copy to the device, not the gather. A `DataLoader`
returns batch i, gathers batch i+1 and starts it on its way with
`backend.transfer.start` (backends DECISIONS), before waiting for batch i
itself. The started batch is used if the next run asks for the same data
set and indices, else dropped; after the last batch of a split the split
starts again (training reshuffled) at once, so the next indices are known.
The order of a split is placed where its data gather fastest (`DataSet.placed_indices`) once
per order, so a batch is a slice of it and no indices are copied per
batch. Indexing GPU data with NumPy indices synchronized host and device
on every batch. No worker processes: they pay off only for per-sample work
(files, decoding, augmentation), which Qewton's datasets do not do.

The order of each epoch is drawn with NumPy on the host. Drawing it on the
device was tried: in TF every fresh value on a GPU waits for the device's
queue, so it gained nothing there and would change the order's semantics
per backend.

## Only training is reshuffled
The samples are shuffled once before they are split, and the training
split again for every epoch. Validation and test keep their batches, so
two validations differ by the model only. `PREDICT`, the phase of a run
that names none, provides all samples in the order of the data set: value
i belongs to sample i.

## A smaller last batch is kept in validation
A phase has at most two batch shapes, so a compiling backend compiles once
more, once. Padding with a mask would reach every loss node. Training
drops the last batch by default (`drop_last=True`), so it compiles once.

## Each rank takes its part of a batch
In a run over N ranks (backends DECISIONS) a source provides the part of
its rank (`DataNode.provide_part`, set by the placement): of n samples,
rank r gets `n//N + (r < n%N)` consecutive ones, rank 0 first. A batch
that does not divide by N is still divided, not held whole by every rank:
the parts exist so that a batch need not fit one device. Means over parts
of unequal size are weighted by their sizes (graphs RU9).

- A DataLoader draws the same order on every rank (a key without the
  rank) and takes its positions of the global batch: in a compiled step a
  shift of the positions, on the host a gather of its part only.
  Validation splits the same way.
- A random sampler draws only its part, from the key of its step with the
  rank folded in: its points differ from those of one rank, as many in
  all. Deterministic sources (a grid, a product, mesh mode, the
  discretization of a plot) take their part of the batch of all ranks, as
  on one rank.
- A source says whether its parts were of equal size (`equal_parts`): a
  backend compiling one program for all ranks needs equal shapes.
- Every rank holds the whole data set (data sets are in memory); reading
  parts per rank is a later step (REQUIREMENTS DA2).
