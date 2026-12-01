"""Run every lab script end-to-end without opening windows (slow: ~2 minutes).

Skipped unless RUN_SCRIPTS=1 is set; the GitHub Actions workflow sets it.
MPI scripts are run with `mpirun -np 4` when mpirun is available.
"""

import glob
import os
import shutil
import subprocess
import sys

import pytest

from conftest import ROOT

pytestmark = pytest.mark.skipif(os.environ.get("RUN_SCRIPTS") != "1",
                                reason="set RUN_SCRIPTS=1 to run every script")

NEEDS_INTERNET = {"ch03-distances/load_diabetes.py"}
SCRIPTS = sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "ch*", "*.py")))
PLAIN = [s for s in SCRIPTS if not s.startswith("ch16-mpi/")]
MPI = [s for s in SCRIPTS if s.startswith("ch16-mpi/")]


@pytest.mark.parametrize("script", PLAIN)
def test_script_runs(script):
    if script in NEEDS_INTERNET and os.environ.get("OFFLINE") == "1":
        pytest.skip("needs internet")
    env = {**os.environ, "MPLBACKEND": "Agg"}          # plt.show() does nothing
    result = subprocess.run([sys.executable, script], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]


@pytest.mark.parametrize("script", MPI)
def test_mpi_script_runs(script):
    mpirun = shutil.which("mpirun", path=os.path.dirname(sys.executable) + os.pathsep
                          + os.environ.get("PATH", ""))
    if mpirun is None:
        pytest.skip("mpirun not found")
    result = subprocess.run([mpirun, "-np", "4", sys.executable, script], cwd=ROOT,
                            capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
