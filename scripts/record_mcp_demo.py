"""Record a real MCP stdio session against a local /v1 API with the fake worker (B2).

    .venv/bin/python scripts/record_mcp_demo.py [--out docs/assets/mcp_demo_transcript.json]

It starts the API in-process (uvicorn thread, fake worker: count = number of photos, so the
count is NOT a measurement), spawns ``countonce-mcp`` over stdio with the official MCP client,
lists the tools, calls ``count_objects`` and writes the exchange. It proves the wiring and the
response shape only. The VLM-vs-tool accuracy comparison needs a live Claude session and real
Modal counts: see docs/MCP.md and docs/GATES.md (B2).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import uvicorn
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from countonce.types import CountResult, Instance, Interval, ModelVersions  # noqa: E402
from tests.test_api_v1 import Env, _img  # noqa: E402


def runner(job, inputs, progress):
    n = len(inputs)
    inst = [
        Instance(i, np.array([float(i), 0, 1]), 0.05, [f"{i}:0"], 2 + i % 2, 0.95 - 0.05 * i)
        for i in range(n)
    ]
    return CountResult(
        prompt=job["prompt"], count=n, interval=Interval(n, n + 1, 0.9, "split_conformal"),
        model_versions=ModelVersions("fake", "fake", "v4"), input_hash="demo",
        instances=inst, per_frame_counts={i: 1 for i in range(n)},
    )  # fmt: skip


async def session(url: str, key: str, photos: list[str]) -> list[dict]:
    log: list[dict] = []
    env = {**os.environ, "COUNTONCE_API_URL": url, "COUNTONCE_API_KEY": key}
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "countonce.mcp_tool"], env=env
    )
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        tools = await s.list_tools()
        log.append(
            {"method": "tools/list", "result": [t.model_dump(mode="json") for t in tools.tools]}
        )
        args = {"photos": photos, "prompt": "oranges on the tree"}
        res = await s.call_tool("count_objects", args)
        log.append({"method": "tools/call", "params": {"name": "count_objects", "arguments": args},
                    "result": [c.model_dump(mode="json") for c in res.content]})  # fmt: skip
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs/assets/mcp_demo_transcript.json"))
    out = ap.parse_args().out
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        e = Env(tmp_path)
        e.worker.runner = runner
        key = e.h["Authorization"].split()[1]
        server = uvicorn.Server(uvicorn.Config(e.app, port=0, log_level="warning"))
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        while not server.started:
            time.sleep(0.05)
        port = server.servers[0].sockets[0].getsockname()[1]
        stop = threading.Event()
        threading.Thread(
            target=lambda: [e.drain() or time.sleep(0.2) for _ in iter(stop.is_set, True)],
            daemon=True,
        ).start()
        photos = []
        for i in range(4):
            p = tmp_path / f"view_{i}.png"
            p.write_bytes(_img(i))
            photos.append(str(p))
        log = asyncio.run(session(f"http://127.0.0.1:{port}", key, [str(p) for p in photos]))
        stop.set()
        server.should_exit = True
    doc = {
        "note": "Real MCP stdio session; backend is the fake worker (count = number of photos). "
        "Protocol/shape demo only, not a measurement.",
        "recorded": time.strftime("%Y-%m-%d"),
        "exchange": log,
    }
    Path(out).write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
