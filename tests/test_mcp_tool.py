"""MCP ``count_objects`` tool (B2): against the real /v1 app + fake worker, plus mocked errors."""

import asyncio
import importlib.util
import json
import tomllib
from pathlib import Path

import httpx
import numpy as np
import pytest

pytest.importorskip("fastapi")

import countonce.mcp_tool as mt  # noqa: E402
from countonce.mcp_tool import count_objects, summarize_objects  # noqa: E402
from countonce.types import CountResult, Instance, Interval, ModelVersions  # noqa: E402
from tests.test_api_v1 import Env, _img  # noqa: E402


def rich_runner(job, inputs, progress):
    n = len(inputs)
    inst = [
        Instance(
            i,
            np.array([float(i), 0.0, 1.0]),
            0.1,
            [f"{i}:0"],
            2 if i else 1,
            0.9 - 0.1 * i,
            seen_once=(i == 0),
            possibly_moving=(i == 1),
        )
        for i in range(n)
    ]
    return CountResult(
        prompt=job["prompt"],
        count=n,
        interval=Interval(max(0, n - 1), n + 1, 0.9, "split_conformal"),
        model_versions=ModelVersions("fake", "fake", "v4"),
        input_hash="h",
        instances=inst,
        per_frame_counts={0: 2, 1: 1},
        warnings=[{"code": "W_TEST", "message": "m", "fix": "f"}],
    )


class Bridge(httpx.BaseTransport):
    """Route httpx calls into the in-process app, running the fake worker after the POST."""

    def __init__(self, env: Env) -> None:
        self.env = env
        env.worker.runner = rich_runner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        r = self.env.c.request(
            request.method,
            request.url.path,
            content=request.content,
            headers=dict(request.headers),
        )
        if request.method == "POST" and request.url.path == "/v1/jobs" and r.status_code == 202:
            self.env.drain()
        return httpx.Response(r.status_code, headers=dict(r.headers), content=r.content)


@pytest.fixture
def photos(tmp_path):
    out = []
    for i in range(3):
        p = tmp_path / f"p{i}.png"
        p.write_bytes(_img(i))
        out.append(str(p))
    return out


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def _call(env, photos, **kw):
    key = env.h["Authorization"].split()[1]
    return count_objects(
        photos, base_url="http://api.test", api_key=key, transport=Bridge(env), poll_s=0, **kw
    )


def test_count_range_objects_and_link(env, photos):
    out = _call(env, photos, prompt="apples")
    assert out["ok"] and out["count"] == 3
    assert set(out["range"]) == {"low", "high", "level", "method"}
    assert out["range"]["low"] <= out["count"] <= out["range"]["high"]
    assert out["warnings"][0]["code"] == "W_TEST"
    o = out["objects"]
    assert o["n"] == 3 and o["n_single_view"] == 1 and o["n_possibly_moving"] == 1
    assert o["per_photo_counts"] == {"0": 2, "1": 1}
    assert o["items"][0]["confidence"] <= o["items"][-1]["confidence"]  # least certain first
    assert out["result_link"] == f"http://api.test/jobs/{out['job_id']}/result"
    assert out["share_link"] is None  # never public unless asked


def test_share_link_only_on_request(env, photos):
    out = _call(env, photos, prompt="apples", share=True)
    assert out["share_link"].startswith("http://api.test/share/")


def test_exemplar_only_is_accepted(env, photos):
    out = _call(env, photos, exemplar={"photo_index": 1, "box": [1, 2, 20, 30]})
    assert out["ok"]
    job = env.store.get(out["job_id"])
    assert json.loads(job["options_json"])["exemplar"]["photo_index"] == 1


@pytest.mark.parametrize(
    "kw",
    [
        {"prompt": ""},
        {"prompt": "x", "exemplar": {"photo_index": 9, "box": [0, 0, 1, 1]}},
        {"prompt": "x", "exemplar": {"photo_index": 0, "box": [0, 0, 1]}},
    ],
)
def test_bad_input_is_typed_error(photos, kw):
    out = count_objects(photos, api_key="k", **kw)
    assert not out["ok"] and out["error"]["code"] == "ERR_INVALID_INPUT"
    assert set(out["error"]) == {"code", "message", "tip", "retryable"}


def test_missing_and_unsupported_photos(tmp_path):
    missing = count_objects([str(tmp_path / "no.jpg")], "a", api_key="k")
    assert "not found" in missing["error"]["message"]
    f = tmp_path / "n.txt"
    f.write_text("x")
    assert count_objects([str(f)], "a", api_key="k")["error"]["code"] == "ERR_UNSUPPORTED_MEDIA"
    assert count_objects([], "a", api_key="k")["error"]["code"] == "ERR_INVALID_INPUT"


def test_missing_api_key(photos, monkeypatch):
    monkeypatch.delenv("COUNTONCE_API_KEY", raising=False)
    out = count_objects(photos, "a")
    assert out["error"]["code"] == "ERR_INVALID_INPUT"
    assert "COUNTONCE_API_KEY" in out["error"]["message"]


def test_api_errors_pass_through(tmp_path, photos):
    env = Env(tmp_path, max_photos=2)
    out = _call(env, photos, prompt="a")
    assert not out["ok"] and out["error"]["code"] == "ERR_TOO_MANY_PHOTOS"
    out = count_objects(
        photos, "a", api_key="bad", base_url="http://api.test", transport=Bridge(env)
    )
    assert out["error"]["code"] == "ERR_UNAUTHENTICATED"


def test_spend_cap_keeps_retry_after(tmp_path, photos):
    env = Env(tmp_path, daily_spend_cap_usd=0.01)
    out = _call(env, photos, prompt="a")
    assert out["error"]["code"] == "ERR_DAILY_SPEND_CAP" and "Retry after" in out["error"]["tip"]


def test_unreachable_server_and_timeout(photos):
    def boom(request):
        raise httpx.ConnectError("down")

    out = count_objects(photos, "a", api_key="k", transport=httpx.MockTransport(boom))
    assert out["error"]["code"] == "ERR_INTERNAL" and out["error"]["retryable"]

    def pending(request):
        if request.method == "POST":
            return httpx.Response(202, json={"id": "j1"})
        return httpx.Response(200, json={"id": "j1", "status": "running"})

    out = count_objects(
        photos, "a", api_key="k", timeout_s=0, poll_s=0, transport=httpx.MockTransport(pending)
    )
    assert out["error"]["code"] == "ERR_TIMEOUT" and out["error"]["retryable"]


def test_failed_job_surfaces_its_code(photos):
    def failed(request):
        if request.method == "POST":
            return httpx.Response(202, json={"id": "j1"})
        return httpx.Response(
            200,
            json={
                "id": "j1",
                "status": "failed",
                "error_code": "ERR_NO_OVERLAP",
                "error_message": "no overlap",
                "tip": "retake",
            },
        )

    out = count_objects(photos, "a", api_key="k", transport=httpx.MockTransport(failed))
    assert out["error"]["code"] == "ERR_NO_OVERLAP" and out["error"]["tip"] == "retake"


def test_summarize_objects_truncates_and_handles_empty():
    assert summarize_objects({})["n"] == 0
    many = {"instances": [{"id": i, "conf": 0.5, "n_views": 2} for i in range(60)]}
    s = summarize_objects(many)
    assert s["n"] == 60 and len(s["items"]) == mt.MAX_OBJECT_ITEMS and s["truncated"]


def test_packaging_and_launcher():
    root = Path(__file__).parents[1]
    meta = tomllib.loads((root / "pyproject.toml").read_text())
    assert meta["project"]["scripts"]["countonce-mcp"] == "countonce.mcp_tool:main"
    assert any(d.startswith("mcp>=1.2,<2") for d in meta["project"]["optional-dependencies"]["mcp"])
    cfg = json.loads((root / "mcp/claude_desktop_config.example.json").read_text())
    assert cfg["mcpServers"]["countonce"]["command"] == "countonce-mcp"
    assert (root / "mcp/server.py").is_file() and (root / "docs/MCP.md").is_file()
    demo = json.loads((root / "docs/assets/mcp_demo_transcript.json").read_text())
    assert "fake worker" in demo["note"]
    assert [e["method"] for e in demo["exchange"]] == ["tools/list", "tools/call"]


def test_module_imports_without_mcp_and_server_registers():
    if importlib.util.find_spec("mcp") is None:
        with pytest.raises(RuntimeError, match=r"countonce\[mcp\]"):
            mt.build_server()
        return
    server = mt.build_server()
    (tool,) = asyncio.run(server.list_tools())
    assert tool.name == "count_objects"
    props = tool.inputSchema["properties"]
    assert {"photos", "prompt", "exemplar", "share"} <= set(props)
    assert tool.inputSchema["required"] == ["photos"]
    assert not ({"api_key", "transport", "base_url"} & set(props))  # test-only overrides hidden
