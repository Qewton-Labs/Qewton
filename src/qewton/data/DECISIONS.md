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
itself. Both are kept, so a repeated step gathers nothing. The order of an
epoch is placed where its data gather fastest (`DataSet.placed_indices`)
once per epoch, so a batch is a slice of it and no indices are copied per
batch. Indexing GPU data with NumPy indices synchronized host and device
on every batch. No worker processes: they pay off only for per-sample work
(files, decoding, augmentation), which Qewton's datasets do not do.

The order of each epoch is drawn with NumPy on the host. Drawing it on the
device was tried: in TF every fresh value on a GPU waits for the device's
queue, so it gained nothing there and would change the order's semantics
per backend.

## A batch follows from its number
Batch n of a phase is a function of seed, phase and n,
and step n of a graph run takes batch n. A step asked for again gives the
same batch, a new graph starting at step n continues the data there, and
no phase or graph changes the batches of another. A position moving
through an order shuffled in place gives none of this: it repeats only its
last step, and the order of all samples shares its memory with the
splits, so shuffling it moves samples from validation into training. The
price: the number of batches of an epoch depends on the batch size, so
changing it in the middle of a phase lands in other epochs.

The splits themselves are stored, not drawn again on load: NumPy may
change the numbers of a seed between versions, and a sample must not
change its split.

## New data is a data set, never a node
What is special about data is its form: what it holds and how samples are
taken. Order, splits, parts per rank and transfers are the same for all
data and hard to get right, so they are written once, in the `DataLoader`.
Samples that can not share a batch (each on one of several meshes) are the
one thing about the order that the data knows; it says so by `groups`. A
loader per kind of data would have to override order, batch ends, counts
and moves together.

Which samples come together can also be a choice of the training (balanced
classes, a curriculum). That is one method of the loader, `epoch_batches`,
not a class of its own: what it needs (labels, weights) is then state of a
node, saved and copied with it, and there is no further concept to learn.
The price is that two such ways are combined by writing a third. It works
on indices only, so ranks, transfers and compiled steps need nothing from
it.

Batches at the end of a group are never dropped in training: a group
smaller than a batch would silently never be trained on. A batch with
fewer samples than ranks raises at the first batch of the phase.

## Only training is shuffled again
The samples are shuffled once before they are split, and the training
split again for every epoch. Validation and test have the same batches in
every epoch, so two validations differ by the model only, and as many steps
as an epoch has batches take every sample once, wherever they start.
`PREDICT`, the phase of a run that names none, provides all samples in the
order of the data set: value i belongs to sample i (group by group, if the
data set has groups).

## A smaller last batch is kept in validation
A phase has at most two batch shapes, so a compiling backend compiles once
more, once. Padding with a mask would reach every loss node. Training
drops the last batch by default (`drop_last=True`), so it compiles once.

## Each rank takes its part of a batch
In a run over N ranks (backends DECISIONS) a source provides the part of
its rank (`DataNode.provide_part`, from its placement): of n samples,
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
