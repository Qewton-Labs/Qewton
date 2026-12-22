# Data: Requirements

What data sources must achieve in runs over several devices (backends
[REQUIREMENTS.md](../backends/REQUIREMENTS.md) R15). [README.md](README.md)
describes the sources, [DECISIONS.md](DECISIONS.md) why they are built as
they are.

Status: done, partial (with the gap named), open.

| ID | Requirement | Acceptance | Tests | Status |
|---|---|---|---|---|
| DA1 | In a run over N ranks a source provides each rank its part of the samples of a batch: a DataLoader its part of the global batch (the same order on every rank, `batch_size` stays global; data in device or host memory, also inside a compiled step), a sampler its part of the points. A batch that does not divide by N is divided into parts of unequal size; fewer samples than ranks raise. | The parts cover the batch in order; runs and trainings on 2 and 3 ranks equal one rank; a random sampler's ranks draw different points, as many in all. | `tests/test_graphs/test_matrix_placed_runs.py` | done |
| DA2 | Later: a data set too large for one process is read per rank in parts. | — | — | open |
