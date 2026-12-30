# Optim Submodule

The `optim` module manages the training, optimization, and hyperparameter tuning of graph-based models. It bridges the gap between the static graph structure and the dynamic training process.

## Key Components
- **`Trainer`**: Manages `OptimizationPhases` (which specify optimizers), callbacks (like progress bars or logging), and device placement.
- **`GraphBasedTrainer`**: The standard trainer that extracts constraints (losses/metrics) and parameters directly from the computation graphs.
- **`Tuner`**: A framework for hyperparameter optimization (HPO). It supports parallel trial execution across multiple devices and logs results to CSV by default. Subclasses could also use specific HPO libraries like Optuna or Ray Tune.
- **`HyperParameter`**: Represents tunable values in the graph (e.g., learning rates, layer widths) that are managed by the `Tuner`.

## Goals
1. **Automated Training Pipelines**: Simplify the process of moving from a graph definition to a trained model.
2. **Scalable Tuning**: Provide built-in support for running multiple trials in parallel using multiprocessing.
3. **State Management**: Robustly track training progress, metrics, and hyperparameter snapshots.
4. **Phase-Based Optimization**: Support complex training schedules where different parts of the model or different objectives are optimized in sequence.

## Parallelism
The `Tuner` uses a worker-queue model to distribute training trials across available CPUs or GPUs, ensuring efficient utilization of hardware during hyperparameter searches.

A trainer without `device` trains every node where it is placed, on the CPU if
never placed; nodes may lie on different devices, their parameters on one.
With `device`, it places all nodes there first:

```python
solver.to(cpu)                                                  # model.to(cuda(0))
trainer = GraphBasedTrainer(phases, graphs, objectives)         # as placed
trainer = GraphBasedTrainer(phases, graphs, objectives, device="cuda")   # all on one GPU
```

One training runs over several devices with a placement as its device:

```python
trainer = GraphBasedTrainer(phases, graphs, objectives, device=DataParallel([cuda(0), cuda(1)]))
trainer.run()
```

Every device is a rank (a process) that trains on its part of the samples;
the gradients are averaged over the ranks, so the ranks stay equal and
the result equals a training on one device up to rounding. Called in one
process (a script, a notebook, an application), `run` starts the ranks
and afterwards the trainer holds the parameters (on the first device) and
the train state of rank 0. A second `run` goes on from there, with the
state of the optimizers, over several devices or on one. Under a launcher (`torchrun`, `srun`), every
process runs the script and is a rank. Callbacks run on every rank; what
acts outside the process (the save directory, logs, the progress bar)
happens in the main process only (`TrainerState.is_main_process`).
Compiled as a whole step (`Compilation.STEP`), the averaging is part of
the compiled step; TensorFlow then compiles it without XLA. In JAX, the
whole step is one program for all ranks: a batch whose size does not
divide by the number of ranks makes its step run eagerly, with a warning.

See [REQUIREMENTS.md](REQUIREMENTS.md) for requirements and
[DECISIONS.md](DECISIONS.md) for design decisions.
