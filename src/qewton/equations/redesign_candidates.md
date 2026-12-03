# Redesign candidates

Findings of the code review of `qewton.equations` and `qewton.fingerprint` that need a
redesign rather than a local fix. Each entry: the problem, and the proposed design.

## 1. One representation of the data attached to a function — done

Data of a function is one `FunctionData(value, on, noisy)` in `Task.data`, its
meaning given by the role (fixed: one value, varying: one per instance, unknown:
observations). Set meshes are in `Task.meshes`. `DataChecker` checks data when it is
given, in `problem.task`, `learn` (which gained `fixed=`) or later with
`task.set_data`, and raises a TaskError; `AnalysisContext` analyses a snapshot of the
task. `Observed` and `LearnedMapping.samples`/`.on` are gone.

## 2. Typed classification records

**Problem.** Classification results are `Fact(subject: object, value: object)`.
Subjects are formatted strings ("u, order 0", "Liquid | Air, interface value", "p, u")
that tests key on; values are bare tuples or enums that consumers re-parse.
`conditions.py` (650 lines) is a set of functions passing a `Context`, and its three
count functions return differently shaped results.

**Design.** Frozen records such as `EquationType(row, PdeType)`,
`BlockType(unknowns, PdeType)`, `ConditionCount(region, where, unknowns, kind, order,
given, needed, rows)` with `missing`, and `SpaceGuess(symbol, space)`; `Fact` stays
the display form. `conditions.py` becomes a `ConditionAnalysis` class that computes the
condition data, the counts and the notes. `Count` and `Counted` are a first step.

## 3. `compile/boundary.py` as classes

**Problem.** 640 lines of functions that thread a `BoundaryContext` and
`(Monomial, Expr, _Entry)` triples; module functions reach into `_Region`'s internals;
`BoundaryContext` is built per equation from eleven arguments.

**Design.** A per-domain `BoundaryContext` (expand, pair, test order, stated
conditions cached) and a per-equation part; `PieceReader` (pieces to entries, normal
and tangential), `ConditionMatcher` (ratios, best match, choice of condition) and
`RegionTreatment` (live pieces, substitution, raw fallback, notes) with
`run(pieces) -> (terms, notes)`.

## 4. `Apply` keeps operands and derivative axes apart

**Problem.** `Apply.args` mixes the expression operands and the derivative axes (a
`Variable`). Consumers slice `args[op.arity]`, printing has to handle `Variable`, and
it causes about 15 `# type: ignore`s.

**Design.** `Apply(op, operands: tuple[Expr, ...], axes: Variable | None)`;
`with_children` replaces only the operands.

## 5. Monomial expansion from operator traits, with a structural order

**Problem.** The expansion rules are keyed by operator identity (`_BILINEAR`,
`_LINEAR`, `op in (OPS.mul, OPS.inner)`), so a registered linear operator is never
expanded. The canonical order of factors uses the printed text, so two different
symbols with the same name can compare wrongly.

**Design.** Derive the rules from operator traits (linearity, arity, `takes_axes`,
new attributes such as `commutative` and `contracts_vectors`), with special cases only
where semantics differ (neg, add, sub, tangential). Give expressions a structural
`sort_key`.

## 6. Shape inference reports instead of raising; `ok` independent of structure

**Problem.** `infer_shapes` raises on conflicts, so `validate` re-runs it to catch the
error and `overview` crashes. `ctx.ok` depends on the signatures, which depend on the
inherited batch axes, the owners, the pairing and the rows: the checks that guard the
structural passes depend on them.

**Design.** `Inference(shapes, defaulted, diagnostics)` that never raises (a
conflicting symbol keeps its first shape), inferred once; signatures without
structural results (inherited axes shown from `ctx.batching`).

## 7. A marker API on discrete geometries

**Problem.** `geometry/markers.py` reads `mesh.marker_labels`, `boundary_faces`,
`faces` and `face_markers` with `getattr`; a typo or another geometry silently reads
as "no markers".

**Design.** `DiscreteGeometry.named_markers() -> {name: (id, dim)}` and
`covers(ids, dim) -> bool` in `qewton.geometries`; `markers.py` becomes a thin adapter.

## 8. No derived state in equality

**Problem.** `Problem.partitions` holds the declared partitions and those derived from
mesh markers, and takes part in equality: a problem written symbolically does not equal
the same problem built from a mesh.

**Design.** Fields of frozen model classes are user input only; derived state
(marker partitions, all sets) goes into `compare=False` fields or cached properties,
e.g. `Problem.declared_partitions` and `Problem.partitions` as a property.

## 9. Smaller ones

- `split_constraint` cuts `lhs ⊥ rhs` as `lhs - rhs`, so `u ⊥ u - ψ` counts as linear.
- Values given for sets (meshes) are not checked; define what a mesh value is
  (`DiscreteGeometry` or a backend mesh).
- Suggestion evidence is built from printed text; fix when the rules move to
  approaches (fingerprint F2).
- Class conversions not done yet: shape inference (`ShapeInference`), validation
  (`Validator`), the coupling graph (`CouplingBuilder`), batch axes (`Influence`).
