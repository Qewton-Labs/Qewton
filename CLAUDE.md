# Working on Qewton

Qewton (`src/qewton`) is a library for professional use with several
deep learning backends. These rules apply to every change.

## Rules to follow

- Design: [docs/CODE_DESIGN.md](docs/CODE_DESIGN.md). In particular: every
  class is a concept; knowledge lives in one place; no type switches and
  no strings standing for concepts (also not lists of attribute or class
  names); small features stay local; no magic (no wrapping or replacing
  methods at runtime).
- Documentation: [docs/CODE_DOCUMENTATION.md](docs/CODE_DOCUMENTATION.md).
  Docstrings and comments read as API documentation, never as development
  history or references to planning files.
- Tests: [tests/README.md](tests/README.md). Test matrices (registry of
  cases, table of expected results, exclusions with reasons, strict xfail
  for known defects) instead of single tests.

## Package documentation

Each package keeps `README.md` (what it does, how to use it),
`REQUIREMENTS.md` (requirements and their status) and `DECISIONS.md` (why
it is so). Each fact is written once, where it belongs. Behaviour is
checked in the code before it is documented.

Larger work uses working files next to them: `SPEC.md` (goals,
requirements, acceptance), `PLAN.md` (architecture, decisions with dates,
open questions, spike results), `TASKS.md` (order of work). When the work
is done they are folded into the package's documents and deleted.

## Way of working

- Design questions are discussed first: a concrete recommendation, then
  code only after it is agreed. Decided points are not reopened.
- Where a quick mechanism seems enough, look for the concept and its
  place instead.
- Larger designs are checked before code against
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
  [docs/USE_CASES.md](docs/USE_CASES.md); say what they do not cover.
  What is postponed still gets its place and name. A design is ready when
  no open question would change a concept.
- Commits only when asked.
- Tests: `python -m pytest -q -p no:cacheprovider -n 8 --dist worksteal`
  while working; add `--slow` (examples, tests in processes of their own,
  GPU sweeps) before a task is reported done.
