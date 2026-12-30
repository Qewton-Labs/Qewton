# Data: Requirements

What data sources must achieve, also in runs over several devices (backends
[REQUIREMENTS.md](../backends/REQUIREMENTS.md) R15). [README.md](README.md)
describes the sources, [DECISIONS.md](DECISIONS.md) why they are built as
they are.

Status: done, partial (with the gap named), open.

| ID | Requirement | Acceptance | Tests | Status |
|---|---|---|---|---|
| DA1 | In a run over N ranks a source provides each rank its part of the samples of a batch: a DataLoader its part of the global batch (the same order on every rank, `batch_size` stays global; data in device or host memory, also inside a compiled step), a sampler its part of the points. A batch that does not divide by N is divided into parts of unequal size; fewer samples than ranks raise. | The parts cover the batch in order; runs and trainings on 2 and 3 ranks equal one rank; a random sampler's ranks draw different points, as many in all. | `tests/test_graphs/test_matrix_placed_runs.py` | done |
| DA2 | Later: a data set too large for one process is read per rank in parts. | — | — | open |
| DA3 | Data, sources and batches of one's own need one class each, without handling ranks, order, devices or loading ahead: a `DataSet` (with `groups` where samples can not share a batch), a `DataNode` with `samples(n)`, a `DataLoader` with `epoch_batches`. | Own classes give the same batches on one and several ranks, eager and in a compiled step. | `tests/test_data/test_matrix_grouped_batches.py`, `test_matrix_own_sources.py`, `test_matrix_own_batches.py` | partial: a group ending in fewer samples than ranks raises; a source on the host makes its samples when the step asks, not ahead; a mesh on a port does not train as a whole step in JAX ([F11](../../../docs/ARCHITECTURE_FINDINGS.md)) |
| DA4 | A batch is a function of seed, phase and step. | Repeated steps, copies, new graphs and ranks take the same batches; no phase changes those of another. | `tests/test_data/test_matrix_batch_order.py` | done |
