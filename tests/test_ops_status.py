"""B3: /status reports worker health, queue length and today's spend vs the cap (80% alert)."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from countonce import ops  # noqa: E402
from countonce.api.app import create_app  # noqa: E402
from countonce.api.v1 import PublicApiConfig  # noqa: E402
from countonce.jobs.store import SqliteJobStore  # noqa: E402

DAY0 = 1_800_000_000.0 - (1_800_000_000.0 % 86400)  # a UTC midnight


def make(tmp_path, **cfg):
    clock = [DAY0 + 3600.0]
    store = SqliteJobStore(tmp_path / "jobs.db", clock=lambda: clock[0])
    app = create_app(store, public_api=PublicApiConfig(**cfg))
    return store, app, TestClient(app), clock


def test_idle_status(tmp_path):
    _, _, client, _ = make(tmp_path, global_daily_spend_cap_usd=10.0)
    s = client.get("/status").json()
    assert s["worker"]["online"] == 0 and s["worker"]["queue_oldest_wait_s"] is None
    assert s["spend"]["spent_usd"] == 0 and s["spend"]["cap_usd"] == 10.0
    assert s["spend"]["alert"] is False and s["alerts"] == []


def test_spend_alert_at_80_percent_and_cap(tmp_path):
    _, app, client, _ = make(tmp_path, global_daily_spend_cap_usd=10.0, daily_spend_cap_usd=None)
    ledger = app.state.spend
    ledger.charge("k1", "u1", 7.9, "a")
    s = client.get("/status").json()
    assert s["spend"]["fraction"] == 0.79 and s["alerts"] == []
    ledger.charge("k1", "u1", 0.1, "b")
    s = client.get("/status").json()
    assert s["spend"]["alert"] and [a["code"] for a in s["alerts"]] == ["SPEND_80"]
    ledger.charge("k2", "u2", 2.0, "c")
    s = client.get("/status").json()
    assert s["spend"]["capped"] and [a["code"] for a in s["alerts"]] == ["SPEND_CAP_REACHED"]


def test_per_key_cap_alerts_without_global_cap(tmp_path):
    _, app, client, _ = make(tmp_path, daily_spend_cap_usd=5.0)
    app.state.spend.charge("k1", "u1", 4.0, "a")
    s = client.get("/status").json()
    assert s["spend"]["cap_usd"] is None and s["spend"]["busiest_key_fraction"] == 0.8
    assert [a["code"] for a in s["alerts"]] == ["SPEND_80"]


def test_spend_resets_next_utc_day(tmp_path):
    _, app, client, clock = make(
        tmp_path, global_daily_spend_cap_usd=10.0, daily_spend_cap_usd=None
    )
    app.state.spend.charge("k1", "u1", 9.0, "a")
    assert client.get("/status").json()["spend"]["alert"]
    clock[0] += 86400
    assert client.get("/status").json()["spend"]["spent_usd"] == 0


def test_worker_down_alert_and_queue_age(tmp_path):
    store, _, client, clock = make(tmp_path)
    store.submit("alice", "p", [])
    clock[0] += 60
    s = client.get("/status").json()
    assert s["worker"]["queued"] == 1 and s["worker"]["queue_oldest_wait_s"] == 60.0
    assert s["alerts"] == []  # waiting only a minute: not yet an alert
    clock[0] += ops.STALE_QUEUE_S
    assert [a["code"] for a in client.get("/status").json()["alerts"]] == ["WORKER_DOWN"]
    store.register_worker("w1", name="laptop")
    s = client.get("/status").json()
    assert s["worker"]["online"] == 1 and s["alerts"] == []
    assert s["worker"]["last_heartbeat_age_s"] == 0.0


def test_status_stays_anonymous(tmp_path, monkeypatch):
    store, app, client, _ = make(tmp_path, global_daily_spend_cap_usd=10.0)
    monkeypatch.setenv("COUNTONCE_PUBLIC_URL", "https://countonce.example/")
    store.submit("alice", "secret prompt", [])
    store.register_worker("w1", name="my-laptop")
    app.state.spend.charge("key-secret-id", "alice", 1.0, "r")
    r = client.get("/status")
    assert r.json()["public_url"] == "https://countonce.example"
    for private in ("secret prompt", "alice", "my-laptop", "key-secret-id"):
        assert private not in r.text


def test_ops_cli_exit_codes(monkeypatch, capsys):
    monkeypatch.setattr(ops, "fetch_alerts", lambda url: [{"code": "SPEND_80", "message": "m"}])
    assert ops.main(["http://x"]) == 1 and "SPEND_80" in capsys.readouterr().out
    monkeypatch.setattr(ops, "fetch_alerts", lambda url: [])
    assert ops.main(["http://x"]) == 0
    assert ops.main([]) == 2

    def boom(url):
        raise OSError("down")

    monkeypatch.setattr(ops, "fetch_alerts", boom)
    assert ops.main(["http://x"]) == 1 and "API_DOWN" in capsys.readouterr().out
