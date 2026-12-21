# Problems: Design Decisions

### One package for everything about a problem

The description of a problem and what is derived from it (its fingerprint, and
later its formulation for a method and the interface for an assistant) live in one
package with one subpackage each, instead of one top-level submodule each. The
subpackages are imported by their full names, so that importing one does not load
the others.

### Dependencies in one direction

`equations` is the base and imports no other subpackage. Everything else reads a
`Task` through the public API of `equations` and never re-derives an analysis it
offers. A question that a subpackage needs answered about a task becomes an
analysis of `equations`.
