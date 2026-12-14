# Algorithms Submodule

The `algorithms` module contains the library of computational building blocks used to construct models. It provides standardized implementations of mathematical, statistical, and neural operations. Is also planned to include more complex algorithms such as Fourier Neural Operators, PCA-Nets, DeepONets, PDE solvers and more.s

## Key Components
- **`Building Blocks`**:
    - **Math**: Basic functions.
    - **Matrix Operations**: MatMul, SVD, and linear algebra.
    - **Statistics**: Reduction operations like Mean, Sum, and Std with support for keep-dims logic.
    - **Reshaping**: Flatten, Transpose, and Slicing operations.

## Goals
1. **Portability**: Write a model once (using the building blocks) and run it on any supported backend. Same operations across all frameworks.
2. **Extensibility**: Provide a clear template for users to wrap their own custom operations or library functions.
3. **Efficiency**: Use fast implementations of backends but combine them in a user-friendly way.

## Implementation Strategy
Subclasses of `Node` typically implement a `forward` method that delegates to `self.implementation`. This allows for a default implementation while providing hooks for framework-specific optimizations when needed. At execution time, the graph will call `forward`, which will use the correct implementation based on the active backend.

## Writing a node
- Declare the configuration of every port in the annotations of `forward`; use one object (e.g. an `EllipsisAxes`) in several annotations for axes the node passes through.
- Implement `relate` only if the node changes dims by their index (see `qewton.config`).
- Make sizes that fix how the node is built `HyperParameter`s and bind the dims of the ports to them (`AxesDim(hp)`); accept None for input sizes inferred from the data (`HyperParameter.size_from`).
- Create weights in `build()`; `setup()` belongs to the library and must not be overridden.
- Create weights as `ParameterNode(shape, init=..., fans=...)`: the `Initializer` (`building_blocks/initializers.py`) draws the values, `Fans` names the axes counting inputs and outputs. A layer takes `weight_init` and `bias_init`; a model passes `weight_init_before(activation)` to a layer followed by an activation, which declares its `weight_init` (He for ReLU, GELU and SoftPlus, Xavier with gain 5/3 for tanh, gain 1 for sigmoid or none).

## Initial values
A parameter draws its initial values from a key of its own: the seed of the outermost graph planned with it (`Graph.seed`, else drawn from the global generator) and its path there, the names of the GraphNodes around it and its own, the n-th parameter of the same path numbered n in the order of the plan. So a model gets the same values however it is built and whatever other models share the graph, and in portable mode the same values in every backend. Same-named nodes side by side in one graph are numbered in build order; give them names to make their values independent of it. The values are drawn when first needed; seeding the graph before then draws them from the new seed.
## Vectorized runs
`Vectorized(node, members, per_member=(), own_parameters=True)` runs `node` for several members in one step, e.g. an ensemble of models or a solver for several coefficients. Inputs listed in `per_member` and every output carry the members along a leading axis; the other inputs are shared. With `own_parameters`, every parameter inside holds one value per member, each drawn with its member number folded into its key; random nodes inside draw different numbers per member. All members have the same structure: shapes cannot differ between them.
- `node` must be traceable and without state.
- After an uncompiled run, `graph.value_of(port, within=(vectorized, ...))` gives the values inside, the members along the leading axis.
- `member(m)` gives a copy of `node` with the parameters of member m, e.g. to keep the best member.
- Training needs no changes. A constraint's default reduction takes the mean over all members, which scales each member's gradient by 1/members (the same steps for Adam, smaller ones for SGD); reduce per member and add (`reduction=`) to train each member exactly as alone.
