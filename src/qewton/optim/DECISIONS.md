# Optim: Design Decisions

## Losses are identified by unique constraint names
Losses are recorded and looked up in the trainer state by name. The
`GraphBasedTrainer` therefore renames constraints that share a name
(`"PDE"`, `"PDE_2"`, ...), in the order of the training objectives, then of
creation. When losses are recorded, two different owners with the same name
raise a `ValueError` instead of silently overwriting each other.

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

## A phase goes on where it stopped
An `OptimizationPhase` keeps its optimizer between runs: the next
`Trainer.run` builds the optimizer for the current parameter values and
loads the state of the previous one (`OptimBackend.state_of`/`load_state`)
and the steps of its schedule. Building anew and loading every time serves
the cases alike: parameters that are new tensors (moved to a device or
another backend), an optimizer of another backend after
`Trainer.to_backend`. `reset` (`Trainer.reset_optimizers`) starts anew, as
every run did before; the tuner resets the copy of the trainer each trial
gets. A state that does not fit (sizes changed) raises instead of being
dropped silently.
