# Use cases

What the structure of Qewton has to allow. Larger designs are walked through
these cases before code is written: a case may need additions, but no design may
make one impossible or need another concept for it. Most cases are not built;
the list sets no order. The structure as it is: [ARCHITECTURE.md](ARCHITECTURE.md).

## Methods

| Use case | What it asks of the structure |
|---|---|
| PINNs, better conditioned losses | derivatives at points, norms as losses, several objectives |
| Operator learning on grids (FNO, DeepONet, PCA-Net) | sizes inferred from data, values fitted to data |
| Operator learning on meshes (GNN, GAOT) | a mesh as a value on a port, a different mesh per sample |
| Discretized physics-informed learning (TensorPILS) | assembled operators, boundary conditions on network outputs, multigrid |
| Linear solves with preconditioners | solvers as nodes that open to their steps, loops, library implementations |
| Algebraic multigrid, multigrid GNNs | one concept for hierarchies |
| Time-dependent problems, ODEs, rollouts | loops over steps, state inside one evaluation |
| Koopman methods | fitted and trained dynamics |
| Nonlinear problems (Newton) | loops, derivatives by the implicit function theorem |
| Stokes, saddle points | several fields, block operators, null spaces |
| Inverse problems | derivatives through solves |
| Shape optimization | derivatives with respect to mesh coordinates |
| Hybrid finite elements and networks | nodes of other libraries inside a training |
| Learned preconditioners | training through a solver, alternating objectives |
| Parameter studies, uncertainty | runs without optimization, operators batched over parameters |
| Eigenvalue problems | solvers with derivative rules |
| Contact, obstacle | active sets, sizes that change |
| Shocks (DG, FVM) | values on cells and faces, adaptive steps |
| Multiphysics coupling | loops over solvers, projection between meshes |
| OpenFOAM and other simulators | opaque nodes, jobs in other processes, stored results |
| Large 3D meshes | evaluation in parts, mixed precision |
| Adaptive refinement | planning anew for a new mesh |
| Ensembles, tuning | many members or trials of one graph |

## Devices, processes and libraries

| Use case | What it asks of the structure |
|---|---|
| Data parallel training | samples divided over ranks, reductions combined |
| Data too large for the GPU, or for one process | loading ahead from host memory or files, each rank its part |
| Parts of a graph on different devices | placement per node, visible transfers with gradients |
| A CPU solver inside a GPU training | the same, together with another library |
| Domain decomposition over GPUs | geometry dims divided, exchange between neighbours |
| Parameters or optimizer state split over GPUs | parameter dims divided |
| Independent branches at the same time | steps that know what they depend on |
| Several backends in one graph | conversion of values where it is asked for |

## Working with graphs

| Use case | What it asks of the structure |
|---|---|
| Plotting after a training | the same graph and new graphs around a trained model |
| Looking at any inner value | every step has a place, its value can be asked for |
| Continuing a training, also one over ranks | optimizer states outside the nodes |
| Loading a graph on another machine | nothing saved depends on its devices |
| A frontend that shows, edits and trains graphs | properties and decisions of the plan as data; training one graph while editing another |
| Own functions and native library code | they run without any declaration |
