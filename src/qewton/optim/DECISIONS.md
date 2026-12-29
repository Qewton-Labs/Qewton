# Optim: Design Decisions

## Losses are identified by unique constraint names
Losses are recorded and looked up in the trainer state by name. The
`GraphBasedTrainer` therefore renames constraints that share a name
(`"PDE"`, `"PDE_2"`, ...), in the order of the training objectives, then of
creation. When losses are recorded, two different owners with the same name
raise a `ValueError` instead of silently overwriting each other.

## Hyperparameters are told apart by identity
Default names repeat ("Learning Rate" of every phase), so a name does not
say which hyperparameter is meant. `set_hyperparameter`, the samples of a
tuning and the conditions of `active_when` therefore take the
hyperparameter itself; what is none of the training raises.

- A copy of a trainer holds copies of its hyperparameters.
  `Trainer.copied_with` copies both together and sets those of the copy.
- Results, Optuna and the queue to the processes of a tuning need text:
  `HyperParameterDAG.names` gives every tuned hyperparameter a name of its
  own (the second one gets `_2`, as constraints do). The processes get
  this table together with the trainer, so its hyperparameters are those
  the trainer holds there.
- The names stay the same from run to run, since the hyperparameters have
  an order: that of the nodes, then of the phases.

## A run has one phase, a constraint names several
`EvaluationPhase` is what a run is for, so it has no member for "always":
`ALWAYS` is the tuple of all phases, the default of what names the phases
it counts in (`Constraint.evaluated_in_mode`, `LogCallback.log_phase`).
A constraint that is evaluated `ALWAYS` takes part in the phases there is
data for; one that names a phase without data raises.

## A validation goes through all validation data
One batch per validation made the loss depend on the batch: trials and
early stopping compared chance. The graph runs for every batch, and the
losses are averaged weighted by the batch sizes, on the device.

- Exact for a loss that is a mean over samples; others (a maximum, a root
  of a mean) are the mean of their values per batch.
- Graphs may hold several loaders: a graph runs as often as the longest
  needs, a constraint counts only the batches of the data it depends on.
- The cost is a run without gradient per batch. `validation_batch_size`
  and `validation_interval` lower it; there is no option to validate on a
  part.
- The table of a tuning has a column per phase of an objective, named as
  in the logs (``validation/mse``, ``train/mse``); validation comes first
  and ranks the trials by default.

## The training step says what is minimized
`TrainingStep.losses` returns `Losses`: the total, which the backend
differentiates, and the losses to record by name. The backends used to add
up all losses themselves, so every constraint evaluated in training was
optimized, objective or not.

- Constraints that are no objectives are computed in the same step from
  the same values. They cost what they do not share with an objective: one
  in a graph of its own costs a run of it in every step, which
  ``evaluated_in_mode=VALIDATION`` avoids.
- Losses are recorded without weights, in training as in validation, so
  the two compare; weights and activation conditions are in the total
  only, which is recorded as ``train/total``.

## The trainer gives the backend the losses as a function of the parameters
An `OptimizationPhase` builds the backend's optimizer from the parameter
values (`trainable_parameters.values()`) and gives the backend's step the
losses as a function of them: `losses_of(values, states)` binds the values
into the parameter nodes, runs the training graphs and returns the losses
by name and the new states. So one trainer, one set of optimizers and
schedulers serve every backend, which differentiates and updates its own
way (backends DECISIONS). Losses by name allow gradients per loss
(adaptive weights), parameter groups with optimizers of their own and
second-order methods later. The step returns the new values and states;
the phase assigns them to the nodes.

## A training step is compiled as a whole
`TrainingStep` (`trainer/training_step.py`) is the losses of one
optimization step as a pure function `losses(values, states, run inputs)`;
the backend compiles it together with the gradient and the update
(`OptimBackend.step_function`). Compiling only the regions of the graph
left the gradient, the update and the steps between regions in Python:
JAX and TF ran 2–100× slower than native code, torch's PINN step was
host-bound (7.6 ms native eager, 1.19 ms as one recorded step).

- `GraphTrainingStep` splits the plan of each training graph
  (`Plan.split`): steps without inputs that cannot run in the step (data
  nodes on another device, samplers with a cache) and untraceable steps
  fed only by them run on the host, their values are *run inputs*; the
  rest is the function. A node that can run in the step (`runs_in_step`:
  a `DataLoader` on its device, a `RandomUniformSampler`) declares its
  inputs (`step_inputs`: the data arrays fixed, order and position
  varying) and computes its output inside the function (`forward_in_step`).
  Data arrays are arguments, never constants of the compiled function.
  Constraint weights are run inputs too, made anew only when they change.
- Losses stay on the device; they become Python floats only where they
  are read (log interval, progress display, callbacks that check values,
  L-BFGS). A conversion in every step stops host and device from
  overlapping (JAX mlp 7.95 → 12.0 ms).
- Callbacks (validation) run before the step, with the parameters as
  constants (`grad.constant`), so no derivative graph over them outlives
  a callback; their runs keep every value (`run(constant=True)`).
- A graph with a step that cannot be in the function (not traceable, or
  of a second backend) trains with compiled regions and the gradient
  outside; the trainer warns once and names the node.
- How a step is compiled is the user's choice, the same in every backend
  (`Compilation`: `STEP`, `REGIONS`, `NONE`), not a decision taken from
  the graph: whether compiling a whole step pays off depends on the
  training's length and on how long the compiler takes (torch 10–15 s for
  a PINN as `STEP`), which only the user knows. `STEP` is the default
  (`compile=True`): the fastest steps, and the same program structure in
  every backend; where it cannot run, the step runs as `REGIONS` with a
  warning naming the reason. `DataLoader(drop_last=True)` is the default, so training
  batches have one shape and compile once.

## An optimizer follows its parameters
`Adam()`, `LBFGS()`, the schedules and the other descriptions name no
backend: a phase builds its optimizer with the backend of its parameters
(`backend_of_parameters`), so a graph moved to another backend is trained
there without moving the trainer. A backend given to the optimizer as well
was a second record of the same fact, which a move left behind; parameters
of several backends in one phase raise.

## A phase goes on where it stopped
An `OptimizationPhase` keeps its optimizer between runs: the next
`Trainer.run` builds the optimizer for the current parameter values and
loads the state of the previous one (`OptimBackend.state_of`/`load_state`)
and the steps of its schedule. Building anew and loading every time serves
the cases alike: parameters that are new tensors (moved to a device or
another backend). `reset` (`Trainer.reset_optimizers`) starts anew, as
every run did before; the tuner resets the copy of the trainer each trial
gets. A state that does not fit (sizes changed) raises instead of being
dropped silently.

## A training over several devices
`GraphBasedTrainer(device=DataParallel([...]))` places its graphs over
the devices (graphs RU9); the step averages the gradients (backends
DECISIONS).

- Called in one process, `run` starts the ranks (`run_on_ranks`); each
  trains a copy of the trainer. Rank 0 returns its parameter and state
  values as data on the CPU, its train state (without the running phase,
  which holds the optimizer built in that process) and the results of its
  callbacks (`Callback.result`); the trainer sets up its graphs on the
  first device and takes them (`take_result`). Under a launcher the
  trainer trains in its own process.
- Every rank starts from the parameters of rank 0 (broadcast at the
  start), so the ranks stay equal step by step.
- Callbacks run on every rank, in the same order at the same steps: what
  they compute communicates (a validation run combines its reductions,
  gathering values gathers from every rank), and a collective one rank
  leaves out waits forever. Decisions taken from their results are then
  equal everywhere.
- What acts outside the process happens once, and the objects acting
  outside know it: loggers, the progress bar and the save directory ask
  `TrainerState.is_main_process` (rank 0 of the optimizers' backend); the
  main process chooses the directory, the ranks agree on it. A callback
  author needs no rule of their own.
- The trainer sets no timeout on its ranks: a training may take days. A
  failing rank ends the training (backends DECISIONS).
