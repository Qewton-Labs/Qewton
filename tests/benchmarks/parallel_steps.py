"""Time per training step of Qewton on 1, 2 and 4 GPUs at the same global
batch, per backend (backends REQUIREMENTS R23, T10).

Cases: those of `backend_steps.py`, at sizes at which one GPU is busy
(`SIZES`): `fno` (FNO 2D, 64×64, batch 128), `deeponet` (batch 4096),
`pinn` (65536 new points per step), `mlp` (batch 16384). Each training is
placed over the GPUs (`DataParallel`), compiled as whole steps
(`Compilation.STEP`), and started by its trainer from its own process.
The time per step is that of rank 0, taken by the analyzer's
`TrainingTimeCallback` (median of windows of `WINDOW` steps after the
warmup); the speedup is the time on one GPU divided by the time on N.

    python tests/benchmarks/parallel_steps.py                  # all, as a table
    python tests/benchmarks/parallel_steps.py --cases fno --backends torch --gpus 1 2
"""

import argparse
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

from backend_steps import WINDOW

#: name -> sizes at which one GPU is busy (the global batch over all GPUs).
SIZES = {
    "fno": {"n_data": 1024, "batch": 128, "grid": 64},
    "deeponet": {"n_data": 16384, "batch": 4096, "sensors": 64},
    "pinn": {"n_points": 65536},
    "mlp": {"n_data": 65536, "batch": 16384},
}
BACKENDS = ["torch", "jax", "tensorflow"]


def _measure(case: str, backend_name: str, gpus: int, warmup: int, steps: int) -> dict:
    """ms per step of rank 0 of a training of `case` placed over `gpus` GPUs."""
    from backend_steps import qewton_trainer

    import qewton
    from qewton.analyzers import Timing, TrainingTimeCallback
    from qewton.config.devices import DataParallel
    from qewton.optim import Compilation

    timing = TrainingTimeCallback(window=WINDOW)
    placement = qewton.cuda(0) if gpus == 1 else DataParallel([qewton.cuda(i) for i in range(gpus)])
    trainer = qewton_trainer(case, backend_name, Compilation.STEP, warmup + steps, [timing], placement, SIZES[case])
    trainer.run(show_progress=False)
    table = timing.report.table(Timing)
    if "rank" in table:
        table = table[table["rank"] == 0]
    measured = table[~table.compile]
    return {"ms": float(measured.seconds_per_unit.median()) * 1e3}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="*", default=list(SIZES))
    parser.add_argument("--backends", nargs="*", default=BACKENDS)
    parser.add_argument("--gpus", nargs="*", type=int, default=[1, 2, 4])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--out", help="file to write the results to as JSON")
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--backend", help=argparse.SUPPRESS)
    parser.add_argument("--n", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        warnings.filterwarnings("ignore")
        print(json.dumps(_measure(args.case, args.backend, args.n, args.warmup, args.steps)))
        return

    env = dict(os.environ, OMP_NUM_THREADS="8",
               PYTHONPATH=os.pathsep.join([str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]))
    results: dict = {}
    print(f"{'case':10} {'backend':11}" + "".join(f"{f'{n} GPU':>18}" for n in args.gpus)
          + "   (ms per step | speedup)")
    for case in args.cases:
        for backend in args.backends:
            row = {}
            for n in args.gpus:
                command = [sys.executable, __file__, "--case", case, "--backend", backend, "--n", str(n),
                           "--warmup", str(args.warmup), "--steps", str(args.steps)]
                done = subprocess.run(command, capture_output=True, text=True, env=env)
                lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
                row[n] = json.loads(lines[-1]) if done.returncode == 0 and lines else {
                    "error": done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "?"}
            results[f"{case}/{backend}"] = row
            one = row.get(1, {}).get("ms")
            cells = [f"{row[n]['ms']:.2f} | {one / row[n]['ms']:.2f}x" if "ms" in row[n] and one
                     else f"{row[n]['ms']:.2f}" if "ms" in row[n] else "error" for n in args.gpus]
            print(f"{case:10} {backend:11}" + "".join(f"{c:>18}" for c in cells), flush=True)
    for key, row in results.items():
        for n, value in row.items():
            if "error" in value:
                print(f"{key} {n} GPU: {value['error']}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
