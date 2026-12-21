"""Test matrix of the CPU threads (`set_cpu_threads`): moment × backend.

Each case runs in a new process, since the setting is process-wide and
some libraries take it only before their first computation. Moments:

- `before`: set before the first computation;
- `after`: set again after a computation.

The expected result per backend is the threads the library reports, or
`warns` if the library cannot take the setting at that moment, or `kept`
if the library has no threads to set (NumPy).
"""

from __future__ import annotations

import subprocess
import sys

import pytest

#: Per library (the backend's name): the expression of the threads the
#: library reports; None: the library has no threads to set.
LIBRARIES = {
    "numpy": None,
    "torch": "__import__('torch').get_num_threads()",
    "tensorflow": "__import__('tensorflow').config.threading.get_intra_op_parallelism_threads()",
    "jax": None,
}

#: Per library and moment: the expected result.
EXPECTED = {
    ("numpy", "before"): "kept",
    ("numpy", "after"): "kept",
    ("torch", "before"): "2",
    ("torch", "after"): "3",
    ("tensorflow", "before"): "2",
    ("tensorflow", "after"): "warns",
    ("jax", "before"): "warns",
    ("jax", "after"): "warns",
}


def _script(library: str, moment: str) -> str:
    threads = LIBRARIES[library]
    setting = ["b.set_cpu_threads(2)"]
    if moment == "after":
        setting += ["backend.math.sum(backend.math.ones((4, 4)))", "b.set_cpu_threads(3)"]
    reported = "'kept'" if threads is None else threads
    return "\n".join(
        [
            "import warnings",
            "import qewton.backends as b",
            f"backend = b.backend_named({library!r})",
            "with warnings.catch_warnings(record=True) as caught:",
            "    warnings.simplefilter('always')",
            *(f"    {line}" for line in setting),
            "warned = any('thread' in str(w.message) for w in caught)",
            f"print('warns' if warned else {reported})",
        ]
    )


@pytest.mark.parametrize("moment", ["before", "after"])
@pytest.mark.parametrize("library", list(LIBRARIES))
def test_cpu_threads(library, moment):
    pytest.importorskip(library)
    result = subprocess.run(
        [sys.executable, "-c", _script(library, moment)], capture_output=True, text=True, timeout=600
    )
    assert result.stdout.strip().splitlines()[-1:] == [EXPECTED[library, moment]], result.stderr[-2000:]


def test_fewer_than_one_thread_is_refused():
    from qewton.backends import set_cpu_threads

    with pytest.raises(ValueError, match="at least one thread"):
        set_cpu_threads(0)
