"""What measuring a training with the summary level of `qewton.analyzers`
costs (analyzers REQUIREMENTS R9, T3): the time per step of the Qewton training of
the benchmark cases (`backend_steps.py`) without measuring callbacks and
with `TrainingTimeCallback` and `MemoryCallback`.

The reference clock is a minimal callback that waits for the device after
the warmup steps and at the end and divides by the steps between. Each run
is a process of its own on one GPU; the two variants alternate `repeats`
times, and the median of each is compared. R9 holds where the summary
level is at most 2 % slower.

    python tests/benchmarks/analyzer_overhead.py
    python tests/benchmarks/analyzer_overhead.py --cases pinn mlp --backends jax --repeats 5
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

from backend_steps import BACKENDS, CASES, qewton_trainer

#: The measuring callbacks of each variant.
VARIANTS = ["plain", "summary"]


def _seconds_per_step(case: str, backend_name: str, variant: str, warmup: int, steps: int) -> float:
    """In the child process: seconds per step of the compiled Qewton
    training, by the reference clock."""
    import qewton
    from qewton.analyzers import MemoryCallback, TrainingTimeCallback
    from qewton.optim.trainer.callbacks.base_callback import Callback

    backend = qewton.backends.backend_named(backend_name)
    device = qewton.cuda(0)

    def sync():
        backend.to_numpy(backend.build_tensor([1.0], qewton.Float32, device) * 2.0)

    class Clock(Callback):
        def on_train_step_end(self, state):
            if state.iteration == warmup:
                sync()
                self.start = time.perf_counter()

        def on_training_end(self, state):
            sync()
            self.seconds = (time.perf_counter() - self.start) / steps

    clock = Clock()
    measuring = [TrainingTimeCallback(), MemoryCallback()] if variant == "summary" else []
    qewton_trainer(case, backend_name, True, warmup + steps, [clock, *measuring]).run(show_progress=False)
    return clock.seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="*", default=[c for c in CASES if c != "mlp-host"])
    parser.add_argument("--backends", nargs="*", default=BACKENDS)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--out", help="file to write the results to as JSON")
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--backend", help=argparse.SUPPRESS)
    parser.add_argument("--variant", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.variant:
        warnings.filterwarnings("ignore")
        seconds = _seconds_per_step(args.case, args.backend, args.variant, args.warmup, args.steps)
        print(json.dumps({"ms": seconds * 1e3}))
        return

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="8",
               PYTHONPATH=os.pathsep.join([str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")]))
    results: dict = {}
    print(f"{'case':12} {'backend':11} {'plain ms':>9} {'summary ms':>11} {'overhead':>9}")
    for case in args.cases:
        for backend in args.backends:
            times: dict = {variant: [] for variant in VARIANTS}
            for _ in range(args.repeats):
                for variant in VARIANTS:
                    command = [sys.executable, __file__, "--case", case, "--backend", backend, "--variant", variant,
                               "--warmup", str(args.warmup), "--steps", str(args.steps)]
                    done = subprocess.run(command, capture_output=True, text=True, env=env)
                    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
                    if done.returncode == 0 and lines:
                        times[variant].append(json.loads(lines[-1])["ms"])
                    else:
                        print(f"{case} {backend} {variant}: {done.stderr.strip().splitlines()[-1:]}", file=sys.stderr)
            if not all(times.values()):
                continue
            plain, summary = (statistics.median(times[variant]) for variant in VARIANTS)
            results[f"{case}/{backend}"] = {"plain": times["plain"], "summary": times["summary"]}
            print(f"{case:12} {backend:11} {plain:9.3f} {summary:11.3f} {100 * (summary / plain - 1):8.1f}%",
                  flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
