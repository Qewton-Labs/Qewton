# Architecture review: findings

Working file, 2026-12-28; delete it when the findings are fixed. Every finding was
reproduced by running code on `main` (38746c3) and on `refactor/flexible-dl-backend`
(3d6628d); the tests were run again on bd53f93, whose lines are cited. The tests in `tests/test_known_defects.py`
state the expected behaviour, one per finding as far as a test makes sense, as strict
xfails. The rules R1–R7 are in [ARCHITECTURE.md](ARCHITECTURE.md), section 5; the
concepts named under "Fix" are proposals (section 8 there).

---

## A. Wrong results without an error

| | What happens | Cause | Fix |
|---|---|---|---|
| **F1** | A constraint that is not passed as a training objective is optimized all the same. A parameter fitted to 1 ends at 3 when a metric in the same graph compares it with 5. The constraints README says the opposite. | `graph_trainer.py:387` gives the training step all constraints evaluated in training; `evaluated_in_mode` is `ALWAYS` by default. | Give the step the objectives only; evaluate the others as metrics. Later: `Objective`. |
| **F2** | A trial that sets the learning rate of the Adam phase sets that of the L-BFGS phase too (1.0 → 0.005), although it is fixed. The same for the width of two FCNs. | `base_trainer.py:228` sets every hyperparameter of that name; default names repeat ("Learning Rate", "FCN Hidden Neurons"). Two *tuned* ones of one name raise, a tuned and a fixed one do not. | Addresses instead of names. At once: refuse a trial value whose name is not unique. |
| **F3** | The results table of a tuning lists the training loss of an objective evaluated in both phases (the default): 0.0 where the validation loss is 1.0. `OptunaTuner` itself optimizes the right one. | `tune_results.py:165` looks for the constraint among names (`obj in ...` instead of `obj.name in ...`). | One word; later addresses. |
| **F4** | A validation evaluates one batch, not the validation data. With a constant model and 50 samples in batches of 10, the recorded validation loss lies between 0.086 and 0.226. Trials are compared by it. | `training_callbacks.py:113` runs the graph once. | Evaluate in parts and combine. At once: a warning if the validation split is larger than a batch. |
| **F5** | `MSEConstraint(relative=True)` divides point by point. For a sine with zero boundary values and a prediction off by 1 % it gives 308; the MSE divided by the variance, as documented, is 0.001. | `metric_constraint.py:150`: the target is summed over features only. | A ratio of norms per sample. At once: sum over all but the batch axes. |
| **F6** | A node used in two graphs has one constant for both: `scale(x, 2)` in one graph and `scale(x, 3)` in another compute 3x in both. | `nodes.py:650`: a constant given while tracking becomes the default of the node's port. | The constant belongs to the place. |
| **F7** | The same for `u[x]`, a slice by Variable: it takes the columns of the graph matched last. Listed as a gap of PL3. | `array_operations.py:83`: `relate` writes to the node. | A binding, kept by the place. |
| **F8** | `fix_node_state()` on a model does nothing: its weights are trained on. | `graph_node.py:258` ignores the node's own state, and the nodes inside keep theirs. | Fix the nodes inside; later the parameters of an `Objective`. |
| **F9** | A derivative through a node that couples the points is wrong, and differently so in reverse and forward mode. For u = x · mean(x): 1.0 everywhere in reverse mode, 0.67 to 1.33 in forward mode, 0.53 to 0.67 is right. It concerns batch normalization, attention, global pooling or a GNN between x and u. | `grad.py:66` assumes that points do not depend on each other; nothing checks it. | Check the path when planning, with the analysis of `Splits` (prototype: 32 lines, no false alarm). |
| **F10** | `graph.run()` without a phase moves samples between training and validation data: after one pass, 5 of 10 validation samples came from the training split. | `data_loader.py:234`: the order for `ALWAYS` is a view of the splits and is shuffled in place. | Fixed on `GraphNeuralNetwork` (a copy); take that commit over. Later: sources as functions of the step. |
| **F11** | A mesh on a port is a constant of a compiled JAX program: a run after the vertices moved gives the old result (0 instead of 10), every mesh compiles anew, and training as a whole step (the default) stops with a `TypeError`. Torch is not affected on the CPU; a GPU was not available for this review. | `backends/jax/base.py:235`: whatever is no array is static. | Hand over the tensors of a bundle. Needed before `MeshDataLoader` is merged. |
| **F12** | Values of one graph are drawn at the points of another, if both use one sampler and the other ran last (`visualize(run=False)`). | `point_sampler.py:520` keeps the points of a run in the geometry. | Read the points from the run: they are the value of the sampler's port. |

## B. Mistakes that are not found while building

| | What happens | Cause | Fix |
|---|---|---|---|
| **F13** | A data set overwrites declared sizes with those of the data: a Variable with 3 components accepts data with 5, a grid of 64 points accepts 32. The user's own objects are changed: one `BatchAxes(None)` for training and test data ends with the size of the test data in both. | `array_data/base.py:158` calls `update_size` on the declaration. | Bind a configuration of its own, as `Instances` does for a `Task` on `NewEquations`; fill open sizes, compare the others. |
| **F14** | Two loaders that shuffle independently can be compared sample by sample. The MSE of a data set with itself is then 16.5 instead of 0. | `BatchAxes` have no content to compare. | Instances. |
| **F15** | Element types get lost. The loader drops the type its data set declares; complex values pass an element-wise node into a `Float32` port, whose configuration then says `Float32`; one configuration object on two ports holds the type of the last. | `data_loader.py:173`; types are merged per edge, not as groups like axes; `nodes.py:487` writes into the declared object. | Pass it on; an element type that several annotations share; one configuration per port. |
| **F16** | Geometries: one without a Variable counts as a placeholder, so 4 edges match 4 vertices. Two equal grids built twice do not match, and the error does not say why ("GeometryAxes([8]) and GeometryAxes([8]) can not be one axes"). | `axes.py:249`; geometries are compared as objects, Variables by content. | Placeholder by type; compare content when objects differ; name both geometries in the error. |
| **F17** | Hyperparameters in a list attribute of a node are not found, so they are neither tuned nor inferred. | `nodes.py:675` scans attributes only. | Look into lists and tuples, or raise. |

## C. Promises and structure

| | What happens | Cause | Fix |
|---|---|---|---|
| **F18** | "Runs of the same step repeat one evaluation" (RU4, `Graph.run`) does not hold for data: step 0 asked for again gives another batch, a new graph starting at step 2 gets the batch of step 0. | The `DataLoader` keeps a position; only the last step is repeated. | Sources as functions of seed, phase and step. |
| **F19** | Tracking is a flag of the process: a node computing in another thread is recorded in the graph being built and returns a `TrackingObject`. The frontend plans to train and edit in one process. | `nodes.py:342`, `graphs.py:2295`: class attributes. | A `ContextVar`, as for the backend in use. |
| **F20** | Geometries hold float32 whatever they are given. The size h of a cell computed from them has a relative error of about 6e-8/h, too much for classical solvers on fine meshes. | `Float32` is written into the geometries 43 times. | A precision that is set once, with R18. |
| **F21** | algorithms, constraints, data, graphs, optim and visualization import each other. | `optim/parameters`, `EvaluationPhase`, `graphs/pipelines` and `data/data_processing` lie in the wrong package. | Three moves; computed, not only estimated. |
| **F22** | A phase cannot choose what it optimizes: always all objectives over all parameters. The optim README names it as goal 4. | `OptimizationPhase` has no argument for it. | `Objective`. |
| **F23** | Without TensorFlow, two test modules cannot be collected, so parallel training is not tested there. | `_marks` in `test_matrix_placed_runs.py` and `test_matrix_placed_training.py` reads the name of a backend that is `None`. | Skip backends that are not installed first. |

Smaller: `DataConfiguration.replace` drops the element type; `DataConfiguration.get_slice`
reads an attribute that does not exist and is never called; `Graph.config_of` tells two
errors apart by the text of their message.

---

## Checked and found right

Matching with places, stand-ins and ellipses; keys of runs and initial values; the
plan with regions, states and derivative paths; fused nodes against their inner graph;
the analysis of `Splits`; moving between backends. The suites for config, graphs, data,
geometries, algorithms, constraints, optim and saving pass with torch 2.16 and JAX 0.12
on the CPU.

Not looked at in depth: visualization, analyzers, TensorFlow, everything on a GPU,
`problems/fingerprint`.

---

## In which order

1. F1, F2, F3, F5, F8, F10, F17 and F23: small, and most give users wrong numbers. A
   warning for F4.
2. F6, F7, F12–F16 and F19 together, as they change where things belong.
3. F11 before the GNN branch is merged. F9 at any time.
4. F4, F18, F20, F21, F22 with the work they belong to (F20 with R18).
