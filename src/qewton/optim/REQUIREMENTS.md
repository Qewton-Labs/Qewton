# Optim: Requirements

What the trainers must achieve beyond the backends' training steps
(backends [REQUIREMENTS.md](../backends/REQUIREMENTS.md): R2, R5, R15 for
data-parallel training). [README.md](README.md) describes how to use
them, [DECISIONS.md](DECISIONS.md) why they are built as they are.

Status: done, partial (with the gap named), open.

| ID | Requirement | Acceptance | Tests | Status |
|---|---|---|---|---|
| O1 | A training over several devices acts outside the process once: logs, progress display, the save directory and saving happen in the main process; callbacks run on every rank in the same order, so what they compute communicates, and decisions on the host (early stopping, training controllers) are equal on every rank. | On 2 ranks a CSV log is written once into one directory; trainings with validation end equal on every rank. | `tests/test_optim/test_matrix_placed_training.py` | done |
| O2 | A trainer that started its ranks holds afterwards what rank 0 reached: parameters, states, train state, the results of its callbacks (analyzer reports). | Parameters, losses and merged measurement reports after a training started by the trainer. | `tests/test_optim/test_matrix_placed_training.py` | done; the history arrives at the end, not while the ranks train |
| O3 | Later: a training is saved and resumed (parameters, optimizer and scheduler state, data position and order, keys and step, trainer state), on one rank and on several. | A resumed training equals an uninterrupted one. | — | open |
| O4 | A trainer without `device` trains every node where it is placed; with one, it places all nodes there first. | Placements before and after a training; a graph never placed trains on the CPU. | `tests/test_optim/test_matrix_trainer_device.py` | done; parameters on several devices raise (backends DECISIONS, "Model parallel training") |
| O5 | A second `run` goes on where the first ended, in every phase: optimizer states, schedules and steps, also after a move to another device or backend, and between one device and several ranks. | Two runs equal one of twice the steps on one device; every change between one device and ranks equals two runs on one device. | `tests/test_optim/test_continued_training.py`, `tests/test_optim/test_matrix_continued_over_ranks.py` | done |
