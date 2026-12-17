"""Test matrix of the example scripts in `examples/backends`: script ×
backend.

Each script chooses its backend in one place (``--backend``) and is
otherwise the same for every backend (backends REQUIREMENTS R4). It runs in a new process,
as a user runs it, with few iterations; the test checks that it trains
and reports its error.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from backend_registry import DL_BACKEND_PARAMS

from qewton.backends import name_of

#: each example runs in a process of its own
pytestmark = pytest.mark.slow

EXAMPLES = Path(__file__).parents[1] / "examples" / "backends"
SCRIPTS = {
    "s1-data-fit": ("s1_data_fit.py", 1),
    "s2-pinn": ("s2_pinn.py", 1),
    "s3-operator-learning": ("s3_operator_learning.py", 3),
}


@pytest.mark.parametrize("backend", DL_BACKEND_PARAMS)
@pytest.mark.parametrize("script", SCRIPTS)
def test_example(backend, script):
    file, reports = SCRIPTS[script]
    name = name_of(backend)
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / file), "--backend", name, "--iterations", "3"],
        capture_output=True, text=True, timeout=900,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    lines = [line for line in result.stdout.splitlines() if "relative L2 error" in line]
    assert len(lines) == reports and all(line.startswith(name) for line in lines), result.stdout[-2000:]
