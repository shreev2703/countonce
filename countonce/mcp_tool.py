"""MCP tool for LLM agents (B2): ``count_objects(photos, prompt, exemplar?)``.

A thin client of the public ``/v1`` Count API (B1), so the heavy reconstruction runs on the
server (Modal L4) and the user's machine needs only ``httpx`` and the ``mcp`` package. The tool
function never raises for user or server mistakes: it returns ``{"ok": False, "error": {code,
message, tip, retryable}}``, so the model can read the tip and recover.

Config (environment): ``COUNTONCE_API_URL`` (default ``http://127.0.0.1:8000``),
``COUNTONCE_API_KEY`` (required), ``COUNTONCE_MCP_TIMEOUT_S`` (default 300).

Success shape::

    {"ok": True, "count": int, "range": {"low", "high", "level", "method"}, "zero_count": bool,
     "warnings": [...], "objects": {"n", "n_single_view", "n_possibly_moving", "mean_confidence",
     "per_photo_counts", "items": [{"id", "n_views", "confidence", "size", "single_view",
     "possibly_moving"}], "truncated": bool}, "job_id": str, "result_link": str,
     "share_link": str | None}

``result_link`` needs the caller's API key. ``share_link`` is only created when ``share=True``,
because it makes the result readable by anyone holding the link.
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Any

import httpx

from countonce.errors import ErrorCode, is_retryable, user_tip

TOOL_NAME = "count_objects"
TOOL_DESCRIPTION = (
    "Count distinct physical objects matching a text prompt (and/or a one-box exemplar) across "
    "several overlapping photos of ONE scene, counting each object once even when it appears in "
    "several photos. Use this instead of estimating the count by eye. Returns the count, a "
    "range (calibrated interval), a per-object summary with confidences, warnings, and a link "
    "to the full result. Photos are local file paths (3+ views from different angles work best)."
)
DEFAULT_URL = "http://127.0.0.1:8000"
MAX_OBJECT_ITEMS = 50
_MEDIA = {".jpg", ".jpeg", ".png", ".webp"}


def _error(
    code: ErrorCode | str, message: str, tip: str | None = None, retryable: bool | None = None
) -> dict[str, Any]:
    c = code.value if isinstance(code, ErrorCode) else code
    known = c in {e.value for e in ErrorCode}
    return {
        "ok": False,
        "error": {
            "code": c,
            "message": message,
            "tip": tip if tip is not None else (user_tip(c) if known else None),
            "retryable": retryable if retryable is not None else (known and is_retryable(c)),
        },
    }


def _api_error(resp: httpx.Response) -> dict[str, Any]:
    """Turn a non-2xx ``/v1`` response (``{"error": {...}}``) into the tool error shape."""
    try:
        body = resp.json()
    except ValueError:
        body = {}
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict) and "code" in err:
        retry_after = resp.headers.get("Retry-After")
        tip = err.get("tip")
        if retry_after:
            tip = f"{tip + ' ' if tip else ''}Retry after {retry_after} s."
        return _error(
            str(err["code"]), str(err.get("message", "")), tip, bool(err.get("retryable"))
        )
    if resp.status_code in (401, 403):
        return _error(
            "ERR_UNAUTHENTICATED", "the API rejected the key", "Check COUNTONCE_API_KEY.", False
        )
    return _error("ERR_INTERNAL", f"unexpected API response: HTTP {resp.status_code}", None, True)


def summarize_objects(result: dict[str, Any]) -> dict[str, Any]:
    """Compact per-object summary from a stored result (``instances`` + ``per_frame_counts``)."""
    inst = result.get("instances") or []
    items = [
        {
            "id": i.get("id"),
            "n_views": i.get("n_views"),
            "confidence": round(float(i.get("conf", 0.0)), 3),
            "size": None if i.get("size") is None else round(float(i["size"]), 4),
            "single_view": bool(i.get("seen_once")),
            "possibly_moving": bool(i.get("possibly_moving")),
        }
        for i in inst
    ]
    items.sort(key=lambda d: (d["confidence"], d["n_views"] or 0))
    confs = [d["confidence"] for d in items]
    return {
        "n": len(items),
        "n_single_view": sum(d["single_view"] for d in items),
        "n_possibly_moving": sum(d["possibly_moving"] for d in items),
        "mean_confidence": round(sum(confs) / len(confs), 3) if confs else None,
        "per_photo_counts": {str(k): v for k, v in (result.get("per_frame_counts") or {}).items()},
        "items": items[:MAX_OBJECT_ITEMS],  # least certain first
        "truncated": len(items) > MAX_OBJECT_ITEMS,
    }


def _load_photos(photos: Any) -> tuple[list[str], dict[str, Any] | None]:
    if not isinstance(photos, list) or not photos or not all(isinstance(p, str) for p in photos):
        return [], _error(ErrorCode.ERR_INVALID_INPUT, "photos must be a non-empty list of paths")
    out: list[str] = []
    for p in photos:
        path = Path(p).expanduser()
        if not path.is_file():
            return [], _error(ErrorCode.ERR_INVALID_INPUT, f"photo not found: {p}")
        if path.suffix.lower() not in _MEDIA:
            return [], _error(
                ErrorCode.ERR_UNSUPPORTED_MEDIA, f"unsupported photo type: {path.name}",
                "Send JPEG, PNG or WebP photos.",
            )  # fmt: skip
        out.append(base64.b64encode(path.read_bytes()).decode())
    return out, None


def _check_exemplar(exemplar: Any, n_photos: int) -> dict[str, Any] | None:
    if exemplar is None:
        return None
    ok = (
        isinstance(exemplar, dict)
        and isinstance(exemplar.get("photo_index"), int)
        and 0 <= exemplar["photo_index"] < n_photos
        and isinstance(exemplar.get("box"), (list, tuple))
        and len(exemplar["box"]) == 4
        and all(isinstance(v, (int, float)) for v in exemplar["box"])
    )
    if not ok:
        return _error(
            ErrorCode.ERR_INVALID_INPUT,
            "exemplar must be {'photo_index': <0-based index>, 'box': [x0, y0, x1, y1]}",
        )
    return None


def count_objects(
    photos: list[str],
    prompt: str = "",
    exemplar: dict[str, Any] | None = None,
    share: bool = False,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout_s: float | None = None,
    poll_s: float = 2.0,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Count ``prompt`` objects across ``photos`` (local paths) via the CountOnce ``/v1`` API.

    Give a text ``prompt``, a one-box ``exemplar`` (pixel box on one of the photos), or both.
    ``base_url``/``api_key``/``timeout_s``/``transport`` override the environment (tests).
    """
    prompt = prompt.strip() if isinstance(prompt, str) else ""
    if not prompt and exemplar is None:
        return _error(ErrorCode.ERR_INVALID_INPUT, "give a text prompt, an exemplar, or both")
    b64, bad = _load_photos(photos)
    if bad:
        return bad
    bad = _check_exemplar(exemplar, len(b64))
    if bad:
        return bad
    key = api_key if api_key is not None else os.environ.get("COUNTONCE_API_KEY", "")
    if not key:
        return _error(
            ErrorCode.ERR_INVALID_INPUT, "COUNTONCE_API_KEY is not set",
            "Create a key and put it in the MCP server's environment (see docs/MCP.md).", False,
        )  # fmt: skip
    base = (base_url or os.environ.get("COUNTONCE_API_URL") or DEFAULT_URL).rstrip("/")
    budget = (
        timeout_s
        if timeout_s is not None
        else float(os.environ.get("COUNTONCE_MCP_TIMEOUT_S", "300"))
    )
    body: dict[str, Any] = {"prompt": prompt, "photos_b64": b64}
    if exemplar is not None:
        body["exemplar"] = {"photo_index": exemplar["photo_index"], "box": list(exemplar["box"])}
    headers = {"Authorization": f"Bearer {key}"}
    try:
        with httpx.Client(
            base_url=base, headers=headers, timeout=60.0, transport=transport
        ) as client:
            r = client.post("/v1/jobs", json=body)
            if r.status_code != 202:
                return _api_error(r)
            job_id = r.json()["id"]
            deadline = time.monotonic() + budget
            while True:
                r = client.get(f"/v1/jobs/{job_id}")
                if r.status_code != 200:
                    return _api_error(r)
                st = r.json()
                if st["status"] == "done":
                    break
                if st["status"] in ("failed", "dead_letter", "deleted"):
                    code = st.get("error_code") or "ERR_INTERNAL"
                    return _error(
                        code, st.get("error_message") or f"job {st['status']}", st.get("tip")
                    )
                if time.monotonic() >= deadline:
                    return _error(
                        "ERR_TIMEOUT", f"job {job_id} was still {st['status']} after {budget:g} s",
                        "The job keeps running; call again later or raise COUNTONCE_MCP_TIMEOUT_S.",
                        True,
                    )  # fmt: skip
                time.sleep(poll_s)
            full = client.get(f"/jobs/{job_id}/result")
            result_row = full.json().get("result", {}) if full.status_code == 200 else {}
            result_doc = result_row.get("result_json") or {}
            share_link = None
            if share:
                s = client.post(f"/jobs/{job_id}/share")
                if s.status_code == 201:
                    share_link = base + s.json()["url"]
    except httpx.TimeoutException:
        return _error("ERR_TIMEOUT", "the CountOnce API did not answer in time", None, True)
    except httpx.HTTPError as exc:
        return _error(
            "ERR_INTERNAL", f"cannot reach the CountOnce API at {base}: {exc.__class__.__name__}",
            "Check COUNTONCE_API_URL and that the server is running.", True,
        )  # fmt: skip
    res = st["result"]
    return {
        "ok": True,
        "count": res["count"],
        "range": res["interval"],
        "zero_count": res["zero_count"],
        "warnings": res["warnings"],
        "objects": summarize_objects(result_doc),
        "job_id": job_id,
        "result_link": f"{base}/jobs/{job_id}/result",
        "share_link": share_link,
    }


def build_server() -> Any:
    """Create the MCP server with ``count_objects`` registered (needs the ``mcp`` extra)."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "The MCP server needs the optional 'mcp' package (v1.x). "
            "Install it with: pip install 'countonce[mcp]'"
        ) from exc
    server = FastMCP("countonce")

    def tool(
        photos: list[str],
        prompt: str = "",
        exemplar: dict[str, Any] | None = None,
        share: bool = False,
    ) -> dict[str, Any]:
        """Count objects across photos. exemplar: {'photo_index': int, 'box': [x0, y0, x1, y1]}."""
        return count_objects(photos, prompt, exemplar, share)

    server.tool(name=TOOL_NAME, description=TOOL_DESCRIPTION)(tool)
    return server


def main() -> None:
    """Console script ``countonce-mcp``: serve over stdio."""
    build_server().run()


if __name__ == "__main__":
    main()
