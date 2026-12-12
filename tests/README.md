# Tests

```bash
python -m pytest -q -p no:cacheprovider -n 8 --dist worksteal          # normal run, ~3 min
python -m pytest -q -p no:cacheprovider -n 8 --dist worksteal --slow   # full run, ~6 min
```

- `--slow` adds the tests marked `slow`: the examples and tests that run in
  processes of their own (import orders, analyzer traces) or fill the GPU's
  memory. Run them before a commit to a shared branch.
- Each parallel worker computes on one thread and sees the GPUs in its own
  order (`cuda(0)` differs between workers), so the workers spread over the
  GPUs (`conftest.py`).
- Most tests are matrices: registries of cases and tables of expected results
  (`backend_registry.py`, `backend_cases.py`).
- `benchmarks/` is not collected: scripts measuring training steps against
  native code (`backend_steps.py`, `step_reports.py`).
