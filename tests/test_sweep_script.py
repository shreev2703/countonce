"""Static checks on scripts/run_cv_gpu_sweeps.sh: order, skip-if-exists, .partial rename."""

import re
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_cv_gpu_sweeps.sh"


def test_script_parses():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_steps_run_r2_then_r3_then_r4():
    text = SCRIPT.read_text()
    markers = ("bench.detector_pr", "bench.detector_sweep", "sweep_ghost_fuji.py --sides")
    order = [text.index(m) for m in markers]
    assert order == sorted(order)


def test_each_step_skips_existing_csv_and_renames_partial():
    text = SCRIPT.read_text()
    for var in "ABC":
        assert re.search(rf'if \[ -f "\${var}" \]; then\s+step "{var}: .*skipping', text), var
    # A and B write to .partial and move it into place; C's driver is the ghost sweep itself.
    for var in "AB":
        assert f'--out "${var}.partial"' in text
        assert f'mv "${var}.partial" "${var}"' in text
    assert "set -euo pipefail" in text  # a failed step must not reach the rename
