"""Reports of the training steps of the benchmark cases (`backend_steps.py`)
for the `ResourceAnalyzer`: where the time and memory of a Qewton step go
against the native step (analyzers REQUIREMENTS, acceptance: the gaps of the
backends' T5 cases explained per component).

Per case, backend and variant one report, saved to `--out`:

- `qewton` (compiled): time per step, peak memory and a trace of a few
  steps (`TrainingTimeCallback`, `MemoryCallback`, `TraceCallback`);
- `qewton-eager`: also the memory split per node (`MemorySplitCallback`);
- `native`: time, peak and trace of the native step (`analyze`).

Each report is taken in a process of its own (a torch trace keeps the
GPU's profiling interface for its process).

    python tests/benchmarks/step_reports.py --cases pinn --backends jax --out reports
    # then, e.g.: ResourceAnalyzer.load("reports/pinn-jax/qewton", "reports/pinn-jax/native")
"""

import argparse
import os
import subprocess
import sys
import warnings
from pathlib import Path

from backend_steps import BACKENDS, CASES, WINDOW, qewton_trainer

VARIANTS = ["qewton", "qewton-eager", "native"]


def _report(case: str, backend_name: str, variant: str, warmup: int, steps: int, traced: int):
    """In the child process: the report of one variant."""
    import qewton
    from native_steps import BUILDERS

    from qewton.analyzers import (
        MemoryCallback,
        MemorySplitCallback,
        PeakMemory,
        ResourceReport,
        Timing,
        Trace,
        TraceCallback,
        TrainingTimeCallback,
        analyze,
    )

    label = f"{case} {backend_name} {variant}"
    if variant == "native":
        qewton.backends.backend_named(backend_name)
        step, _ = BUILDERS[backend_name]()[case.removesuffix("-host")](**CASES[case], compiled=False)
        return analyze(step, [Timing(window=WINDOW), PeakMemory(), Trace(units=traced, skip=warmup)],
                       warmup=1, units=warmup + steps, label=label)
    callbacks = [TrainingTimeCallback(window=WINDOW), MemoryCallback(), TraceCallback(units=traced, skip=warmup)]
    if variant == "qewton-eager":
        callbacks.append(MemorySplitCallback(skip=warmup))
    qewton_trainer(case, backend_name, variant == "qewton", warmup + steps, list(callbacks)).run(show_progress=False)
    return ResourceReport.joined([callback.report for callback in callbacks], label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="*", default=list(CASES))
    parser.add_argument("--backends", nargs="*", default=BACKENDS)
    parser.add_argument("--variants", nargs="*", default=VARIANTS)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--traced", type=int, default=5, help="steps traced (after the warmup)")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--out", default="step_reports", help="directory of the saved reports")
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--backend", help=argparse.SUPPRESS)
    parser.add_argument("--variant", help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = Path(args.out)
    if args.variant:
        warnings.filterwarnings("ignore")
        import qewton

        report = _report(args.case, args.backend, args.variant, args.warmup, args.steps, args.traced)
        qewton.save(report, out / f"{args.case}-{args.backend}" / args.variant, replace=True)
        return

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="8",
               PYTHONPATH=os.pathsep.join([str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]))
    for case in args.cases:
        for backend in args.backends:
            for variant in args.variants:
                if variant == "native" and case == "mlp-host":
                    continue
                command = [sys.executable, __file__, "--case", case, "--backend", backend, "--variant", variant,
                           "--warmup", str(args.warmup), "--steps", str(args.steps), "--traced", str(args.traced),
                           "--out", str(out)]
                done = subprocess.run(command, capture_output=True, text=True, env=env)
                status = "ok" if done.returncode == 0 else done.stderr.strip().splitlines()[-1:]
                print(f"{case:12} {backend:11} {variant:13} {status}", flush=True)


if __name__ == "__main__":
    main()
