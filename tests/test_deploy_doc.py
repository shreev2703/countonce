"""docs/DEPLOY.md stays tied to the code: every documented variable and command exists."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs" / "DEPLOY.md").read_text()


def test_documented_env_vars_exist_in_the_code():
    names = set(re.findall(r"`(COUNTONCE_[A-Z0-9_]+)", DOC))
    assert {"COUNTONCE_PUBLIC_URL", "COUNTONCE_V1_GLOBAL_DAILY_SPEND_CAP_USD"} <= names
    sources = "\n".join(
        p.read_text(errors="ignore")
        for base in ("countonce", "web/src", "scripts", ".env.example")
        for p in ([ROOT / base] if (ROOT / base).is_file() else (ROOT / base).rglob("*"))
        if p.is_file() and p.suffix in {".py", ".ts", ".tsx", ".example", ".sh"}
    )
    missing = {
        n for n in names if n.removeprefix("COUNTONCE_V1_") not in sources and n not in sources
    }
    assert not missing, f"documented but absent from code: {sorted(missing)}"


def test_documented_files_and_modules_exist():
    assert (ROOT / "deploy" / "MODAL_DEPLOY.md").is_file()
    assert (ROOT / "deploy" / "modal_worker.py").is_file()
    assert (ROOT / "scripts" / "start_worker.sh").is_file()
    assert (ROOT / "countonce" / "ops.py").is_file()
    assert "python -m countonce.ops" in DOC


def test_documented_status_fields_match_the_api(tmp_path):
    from fastapi.testclient import TestClient

    from countonce.api.app import create_app
    from countonce.jobs.store import SqliteJobStore

    body = TestClient(create_app(SqliteJobStore(tmp_path / "j.db"))).get("/status").json()
    for field in re.findall(r"`((?:worker|spend)\.[a-z_]+)`", DOC):
        group, key = field.split(".")
        assert key in body[group], field
    for code in ("SPEND_80", "SPEND_CAP_REACHED", "WORKER_DOWN"):
        assert code in DOC
