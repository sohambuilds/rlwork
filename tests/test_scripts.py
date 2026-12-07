"""Every CLI script imports cleanly when run the way the runbook runs it (python scripts/x.py)."""

import glob
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCRIPTS = sorted(glob.glob(os.path.join(ROOT, "scripts", "*.py")))


def test_no_script_shadows_the_standard_library():
    # scripts/ is sys.path[0] when a script runs; e.g. a scripts/select.py breaks `import socket`.
    names = {os.path.splitext(os.path.basename(p))[0] for p in SCRIPTS}
    assert not names & set(sys.stdlib_module_names)


@pytest.mark.parametrize("script", SCRIPTS, ids=os.path.basename)
def test_script_help(script):
    out = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, cwd=ROOT,
                         timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "usage:" in out.stdout
