# Problems Submodule

Problems as they read on paper, and what follows from them for a method. Each
subpackage is imported by its full name, e.g. `qewton.problems.equations`; this
package re-exports nothing.

| Subpackage | Contents |
|---|---|
| `equations` | sets, expressions and constraints written like the mathematics, the data of their functions, `Task` and its analyses |
| `fingerprint` | the features and measurements of a task, and the approaches that fit it, ranked with reasons |
| `formulations` | a task as the pieces of a method: the residuals at points a PINN trains on, and the signature of each model |

The subpackages depend in one direction: `equations` uses no other subpackage, and
`fingerprint` and `formulations` build on `equations`.

See [DECISIONS.md](DECISIONS.md) for design decisions.
