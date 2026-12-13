"""Crash-safe writes, one-writer-per-CSV sweeps and the shared GPU lock (CPU only)."""

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from bench.runner import Job, RunOutput, read_rows, run_jobs
from countonce import gpu_lock
from countonce.io_atomic import (
    WriterBusyError,
    atomic_open,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    exclusive_writer,
)

REPO = Path(__file__).resolve().parents[1]


def test_atomic_json_and_csv_roundtrip(tmp_path):
    p = tmp_path / "deep" / "r.json"
    atomic_write_json(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1} and p.read_text().endswith("\n")
    c = tmp_path / "t.csv"
    atomic_write_csv(c, [{"x": 1, "y": 2}], fieldnames=["x", "y"])
    assert c.read_text().splitlines() == ["x,y", "1,2"]
    atomic_write_csv(c, [["h"], [3]])
    assert c.read_text().splitlines() == ["h", "3"]


def test_crash_mid_write_keeps_the_old_file_and_no_temp(tmp_path):
    p = tmp_path / "result.json"
    atomic_write_text(p, "old\n")
    with pytest.raises(RuntimeError), atomic_open(p) as fh:
        fh.write("half of the new con")
        raise RuntimeError("killed")
    assert p.read_text() == "old\n"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["result.json"]


def test_permissions_of_an_existing_target_survive(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("x")
    p.chmod(0o640)
    atomic_write_text(p, "y")
    assert stat.S_IMODE(p.stat().st_mode) == 0o640
    with pytest.raises(ValueError):
        atomic_open(p, "a").__enter__()


def test_exclusive_writer_refuses_a_second_writer(tmp_path):
    csv_path = tmp_path / "grid.csv"
    with exclusive_writer(csv_path):
        with pytest.raises(WriterBusyError, match=str(os.getpid())), exclusive_writer(csv_path):
            pass
    with exclusive_writer(csv_path):  # released on exit
        pass


def _job(i):
    return Job(scene_id=f"s{i}", split="test", method="m", n_views=3, sample="even", config={})


def test_two_sweeps_on_one_csv_cannot_collide(tmp_path):
    csv_path = tmp_path / "sweep.csv"
    fn = lambda job: RunOutput(pred=1.0, gt=1.0)  # noqa: E731
    with exclusive_writer(csv_path), pytest.raises(WriterBusyError):
        run_jobs([_job(0)], fn, csv_path)
    assert run_jobs([_job(0), _job(1)], fn, csv_path) == (2, 0, 0)
    assert run_jobs([_job(0), _job(1)], fn, csv_path) == (0, 2, 0)  # resume still works
    assert len(read_rows(csv_path)) == 2


@pytest.fixture
def lockdir(tmp_path, monkeypatch):
    monkeypatch.setenv("COUNTONCE_LOCK_DIR", str(tmp_path / "locks"))
    return tmp_path / "locks"


def test_gpu_lock_is_exclusive_and_reports_its_holder(lockdir):
    assert gpu_lock.holder() is None
    with gpu_lock.gpu_lock("ablation A"):
        h = gpu_lock.holder()
        assert h is not None and h["label"] == "ablation A" and h["pid"] == os.getpid()
        with pytest.raises(gpu_lock.GpuBusyError), gpu_lock.gpu_lock("B"):
            pass
        t0 = time.monotonic()
        with (
            pytest.raises(gpu_lock.GpuBusyError),
            gpu_lock.gpu_lock("B", wait=True, timeout=0.3, poll_s=0.1),
        ):
            pass
        assert time.monotonic() - t0 >= 0.3
    assert gpu_lock.holder() is None


def test_gpu_lock_cli_runs_returns_code_and_refuses_when_held(lockdir, capsys):
    env = {**os.environ, "COUNTONCE_LOCK_DIR": str(lockdir), "PYTHONPATH": str(REPO)}
    rc = gpu_lock.main(
        ["run", "--after-tmux", "no-such-session-xyz", "--", sys.executable, "-c", "exit(3)"]
    )
    assert rc == 3
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; from countonce.gpu_lock import gpu_lock\n"
            "with gpu_lock('other'):\n    print('held', flush=True); time.sleep(30)",
        ],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        assert gpu_lock.main(["run", "--", sys.executable, "-c", "exit(0)"]) == 75
        gpu_lock.main(["status"])
        assert '"label": "other"' in capsys.readouterr().out
    finally:
        holder.kill()
        holder.wait()
        if holder.stdout is not None:
            holder.stdout.close()
    assert gpu_lock.main(["run", "--", sys.executable, "-c", "exit(0)"]) == 0  # freed by death


def test_gpu_lock_child_keeps_the_lock_when_the_wrapper_dies(lockdir, tmp_path):
    env = {**os.environ, "COUNTONCE_LOCK_DIR": str(lockdir), "PYTHONPATH": str(REPO)}
    flag = tmp_path / "child_started"
    child = (
        "import os, pathlib, time; "
        f"pathlib.Path({str(flag)!r}).write_text(str(os.getpid())); time.sleep(30)"
    )
    wrapper = subprocess.Popen(
        [sys.executable, "-m", "countonce.gpu_lock", "run", "--", sys.executable, "-c", child],
        env=env,
        stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20
        while not (flag.exists() and flag.read_text()) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert flag.exists()
        wrapper.kill()  # SIGKILL: no chance to forward anything
        wrapper.wait()
        assert gpu_lock.holder() is not None  # the orphaned job still holds the GPU
    finally:
        if flag.exists() and flag.read_text():
            try:
                os.kill(int(flag.read_text()), 9)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 10
    while gpu_lock.holder() is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert gpu_lock.holder() is None


def test_gpu_lock_run_reports_a_signal_death_as_128_plus_signal(lockdir):
    code = "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"
    assert gpu_lock.run([sys.executable, "-c", code], "sig", wait=False, timeout=None) == 143
