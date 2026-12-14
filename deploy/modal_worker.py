"""CountOnce serverless GPU worker on Modal (scale-to-zero).

    modal deploy deploy/modal_worker.py
    COUNTONCE_MODAL_GPU=A10G COUNTONCE_REQUIRE_TOKEN=1 modal deploy deploy/modal_worker.py

POST JSON to the printed ``web`` URL (CORS-enabled; ``GET /health`` for a ping):

    {"images": ["https://.../a.jpg", ...],      # or "frames_b64": ["<base64 jpeg>", ...]
     "prompt": "red apples", "assoc": "v2"}

and receive the standard ``result.json`` payload (``CountResult.to_dict()``). Weights
(facebook/VGGT-1B, IDEA-Research/grounding-dino-tiny) are cached in a Modal Volume so cold starts
after the first one do not re-download them. See deploy/MODAL_DEPLOY.md and docs/SELF_HOSTING.md.

Deploy-time settings (read by ``modal deploy`` on your machine, then fixed in the deployment):

    COUNTONCE_MODAL_GPU          GPU class, default L4 (also A10G, T4; see GPU below)
    COUNTONCE_MODAL_SCALEDOWN_S  idle seconds before a container stops, default 120
    COUNTONCE_MAX_CONTAINERS     hard cap on parallel GPUs, default 3 (your worst-case spend rate)
    COUNTONCE_MAX_CONCURRENT     jobs per container, default 2
    COUNTONCE_MAX_FRAMES         photos per job, default 32
    COUNTONCE_REQUIRE_TOKEN=1    require ``Authorization: Bearer <WORKER_TOKEN>``
    COUNTONCE_ALLOWED_ORIGINS    CORS allow-list for browser callers
    COUNTONCE_INVITE_CODES       comma-separated codes; when set, a count needs ``X-Invite-Code``

Keeping the bill at $0 when idle: nothing here runs unless a request arrives (``min_containers=0``),
and a container stops ``COUNTONCE_MODAL_SCALEDOWN_S`` after its last request, so an idle deployment
costs nothing. To bound what an active one can cost, set a workspace spending limit in the Modal
dashboard (Settings, Usage and Billing); at the limit Modal stops starting containers. Setting it
to the plan's included monthly credit keeps the bill at $0, at the price of the endpoint going
unavailable once the credit is used. ``COUNTONCE_MAX_CONTAINERS`` caps the spend *rate*
(GPUs x hourly price); the spending limit caps the *total*. Check modal.com/pricing for the current
included credit and per-GPU prices before relying on either number.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import ipaddress
import os
import socket
import tempfile
import threading
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import modal

try:  # fastapi is in the container image; the machine running `modal deploy` may not have it
    from fastapi import HTTPException, Request
except ImportError:
    HTTPException = Request = Any

APP_NAME = "countonce-worker"
HF_CACHE = "/root/.cache/huggingface"
# GPU class (a Modal GPU string). L4 (24 GB) is the default and A10G (24 GB) the same size; both are
# expected to fit VGGT-1B at the 32-frame cap. T4 (16 GB) is the cheapest but tighter: lower
# COUNTONCE_MAX_FRAMES if it runs out of memory. None of these has been run on Modal yet.
GPU = os.environ.get("COUNTONCE_MODAL_GPU", "L4")
SCALEDOWN_S = int(os.environ.get("COUNTONCE_MODAL_SCALEDOWN_S", "120"))  # idle s before scale-to-0
# Cost guardrails (E5). Every limit is enforced before the GPU is touched and fails with a typed
# `GuardrailError` (HTTP status + stable `code`) so the web client can explain it.
MAX_FRAMES = int(os.environ.get("COUNTONCE_MAX_FRAMES", "32"))  # hard per-job frame cap
MIN_FRAMES = 2
MAX_IMAGES = MAX_FRAMES  # back-compat alias
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_REQUEST_BYTES = 96 * 1024 * 1024  # whole JSON body (base64 inflates by ~4/3)
MAX_LONG_SIDE_PX = 1568  # larger images are downscaled before reconstruction
MAX_PIXELS = 100_000_000  # decode-bomb guard, checked before the image is decoded
MAX_CONCURRENT_JOBS = int(os.environ.get("COUNTONCE_MAX_CONCURRENT", "2"))  # per container
MAX_CONTAINERS = int(os.environ.get("COUNTONCE_MAX_CONTAINERS", "3"))  # cluster-wide GPU cap
ASSOCS = ("v1", "v2")
# Bearer token, the same `Authorization: Bearer <key>` scheme the web proxy and the API use:
# `modal secret create countonce-worker-token WORKER_TOKEN=...` and deploy with
# COUNTONCE_REQUIRE_TOKEN=1 (docs: deploy/MODAL_DEPLOY.md). Without it the endpoint is open, which
# is only acceptable for a browser-direct demo with tight CORS and caps. With it, a deployment whose
# secret lacks WORKER_TOKEN refuses every count (503) instead of silently running open.
REQUIRE_TOKEN = os.environ.get("COUNTONCE_REQUIRE_TOKEN") == "1"
SECRETS = [modal.Secret.from_name("countonce-worker-token")] if REQUIRE_TOKEN else []

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "fastapi[standard]",
        "torch",
        "torchvision",
        "transformers>=4.45",
        "huggingface_hub",
        "safetensors",
        "numpy",
        "pillow",
        "scipy",
        "pyyaml",
        "pyarrow>=15",
        "opencv-python-headless",
        "pydantic>=2",
        "vggt @ git+https://github.com/facebookresearch/vggt.git"
        "@a288dd0f14786c93483e45524328726ab7b1b4ce",
    )
    .env(
        {
            "HF_HOME": HF_CACHE,
            "COUNTONCE_REQUIRE_TOKEN": "1" if REQUIRE_TOKEN else "0",
            # The container re-imports this module; pin the deploy-time values so the in-container
            # guardrails (frame cap, job slots) match what `modal deploy` registered.
            "COUNTONCE_MODAL_GPU": GPU,
            "COUNTONCE_MODAL_SCALEDOWN_S": str(SCALEDOWN_S),
            "COUNTONCE_MAX_FRAMES": str(MAX_FRAMES),
            "COUNTONCE_MAX_CONCURRENT": str(MAX_CONCURRENT_JOBS),
            "COUNTONCE_MAX_CONTAINERS": str(MAX_CONTAINERS),
            "COUNTONCE_ALLOWED_ORIGINS": os.environ.get("COUNTONCE_ALLOWED_ORIGINS", ""),
            "COUNTONCE_INVITE_CODES": os.environ.get("COUNTONCE_INVITE_CODES", ""),
            # E7: face/plate blur is on by default; set COUNTONCE_PRIVACY_BLUR=0 to opt out.
            "COUNTONCE_PRIVACY_BLUR": os.environ.get("COUNTONCE_PRIVACY_BLUR", "1"),
            "COUNTONCE_PRIVACY_MODEL": os.environ.get("COUNTONCE_PRIVACY_MODEL", ""),
        }
    )
    # The countonce package from this checkout (it is not published to PyPI).
    .add_local_python_source("countonce")
)
hf_cache = modal.Volume.from_name("countonce-hf-cache", create_if_missing=True)


class GuardrailError(ValueError):
    """A request rejected by a cost guardrail. ``code`` is stable; ``status`` is the HTTP status."""

    def __init__(self, code: str, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.status = status

    def to_detail(self) -> dict[str, str]:
        return {"code": self.code, "message": str(self)}


_job_slots = threading.BoundedSemaphore(MAX_CONCURRENT_JOBS)


def downscale_image(path: Path, max_side: int = MAX_LONG_SIDE_PX) -> bool:
    """Shrink ``path`` in place so its longer side is <= ``max_side``; True if it was resized."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            w, h = im.size
            if w * h > MAX_PIXELS:
                raise GuardrailError("image_too_many_pixels", f"{path.name} is {w}x{h} px")
            if max(w, h) <= max_side:
                return False
            im.load()
            scale = max_side / max(w, h)
            out = im.convert("RGB").resize(
                (max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS
            )
    except GuardrailError:
        raise
    except Exception as exc:  # noqa: BLE001 (any decode failure is the client's bad image)
        raise GuardrailError("image_unreadable", f"{path.name} is not a readable image") from exc
    out.save(path, quality=92) if path.suffix != ".png" else out.save(path)
    return True


def _check_url(url: str) -> None:
    """Allow only public http(s) hosts so the worker cannot be pointed at internal services."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"unsupported image URL: {url!r}")
    for info in socket.getaddrinfo(parts.hostname, parts.port or 443):
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise ValueError(f"image URL resolves to a non-public address: {parts.hostname}")


def _suffix(name: str) -> str:
    ext = Path(urllib.parse.urlsplit(name).path).suffix.lower()
    return ext if ext in (".jpg", ".jpeg", ".png") else ".jpg"


def materialize_inputs(payload: dict[str, Any], dest: Path) -> list[Path]:
    """Write the payload's images (URLs or base64 frames) to ``dest`` in order; return the paths."""
    urls = payload.get("images") or []
    frames = payload.get("frames_b64") or []
    if bool(urls) == bool(frames):
        raise GuardrailError("bad_payload", "send exactly one of 'images' (URLs) or 'frames_b64'")
    items = urls or frames
    if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
        raise GuardrailError("bad_payload", "'images' / 'frames_b64' must be a list of strings")
    if len(items) > MAX_FRAMES:
        raise GuardrailError(
            "too_many_frames", f"at most {MAX_FRAMES} images per job, got {len(items)}"
        )
    if len(items) < MIN_FRAMES:
        raise GuardrailError(
            "too_few_frames", f"need at least {MIN_FRAMES} images, got {len(items)}"
        )
    paths = []
    for i, item in enumerate(items):
        if urls:
            _check_url(item)
            with urllib.request.urlopen(item, timeout=30) as resp:  # noqa: S310 (checked above)
                data = resp.read(MAX_IMAGE_BYTES + 1)
            path = dest / f"{i:04d}{_suffix(item)}"
        else:
            try:
                data = base64.b64decode(item, validate=True)
            except binascii.Error as exc:
                raise GuardrailError("bad_payload", f"frames_b64[{i}] is not valid base64") from exc
            path = dest / f"{i:04d}.jpg"
        if len(data) > MAX_IMAGE_BYTES:
            raise GuardrailError(
                "image_too_large",
                f"image {i} exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB",
                status=413,
            )
        path.write_bytes(data)
        paths.append(path)
    return paths


def check_token(authorization: str | None) -> None:
    """Enforce ``Authorization: Bearer <WORKER_TOKEN>`` when a token is configured (or required)."""
    token = os.environ.get("WORKER_TOKEN", "")
    if not token:
        if os.environ.get("COUNTONCE_REQUIRE_TOKEN") == "1":
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "token_not_configured",
                    "message": "COUNTONCE_REQUIRE_TOKEN=1 but the secret has no WORKER_TOKEN",
                },
            )
        return
    if not hmac.compare_digest((authorization or "").encode(), f"Bearer {token}".encode()):
        raise HTTPException(status_code=401, detail="missing or invalid bearer token")


def check_invite(code: str | None) -> None:
    """Enforce ``X-Invite-Code`` when ``COUNTONCE_INVITE_CODES`` is set (403 with a typed code).

    There is no daily job quota here: the worker keeps no state between requests. Cap the spend
    with ``COUNTONCE_MAX_CONTAINERS`` and the Modal workspace spending limit instead."""
    from countonce.api import guardrails as g

    try:
        g.check_invite_code(code, g.parse_invite_codes(os.environ.get("COUNTONCE_INVITE_CODES")))
    except g.GuardrailError as exc:
        raise HTTPException(
            status_code=exc.status,
            detail={"code": exc.code, "message": exc.message, "tip": exc.tip},
        ) from exc


def count_payload(
    payload: Any, authorization: str | None, models: tuple[Any, Any]
) -> dict[str, Any]:
    """Validate the request, run the pipeline, return the result.json payload."""
    from countonce.config import Config
    from countonce.ingest.privacy import upload_privacy_options
    from countonce.pipeline import run

    check_token(authorization)
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="body must be a JSON object")
    prompt = payload.get("prompt")
    assoc = payload.get("assoc", "v2")
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(status_code=422, detail="'prompt' is required")
    if assoc not in ASSOCS:
        raise HTTPException(status_code=422, detail=f"'assoc' must be one of {ASSOCS}")
    if not _job_slots.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail=GuardrailError(
                "busy", "the worker is at capacity; retry shortly", status=429
            ).to_detail(),
            headers={"Retry-After": "30"},
        )
    try:
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "in").mkdir()
            try:
                inputs = materialize_inputs(payload, root / "in")
                for img in inputs:
                    downscale_image(img)
            except GuardrailError as exc:
                raise HTTPException(status_code=exc.status, detail=exc.to_detail()) from exc
            except ValueError as exc:
                raise HTTPException(
                    status_code=422, detail={"code": "bad_payload", "message": str(exc)}
                ) from exc
            detector, reconstructor = models
            result = run(
                inputs,
                prompt.strip(),
                Config(
                    assoc=assoc,
                    out_dir=root / "out",
                    max_frames=MAX_FRAMES,
                    **upload_privacy_options(),
                ),
                detector=detector,
                reconstructor=reconstructor,
                export=False,
            )
            return result.to_dict()
    finally:
        _job_slots.release()


def check_content_length(header: str | None) -> None:
    """Reject an oversized body from its declared length (413) before any work is done."""
    try:
        declared = int(header) if header is not None else 0
    except ValueError:
        raise HTTPException(
            status_code=400, detail={"code": "bad_payload", "message": "invalid content-length"}
        ) from None
    if declared > MAX_REQUEST_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "request_too_large",
                "message": f"request exceeds {MAX_REQUEST_BYTES // (1024 * 1024)} MiB",
            },
        )


def allowed_origins() -> list[str]:
    """Comma-separated COUNTONCE_ALLOWED_ORIGINS (set at deploy time); ``*`` when unset.

    The endpoint uses a bearer token, never cookies, so ``*`` leaks no ambient credentials; pin the
    Vercel origin in production (deploy/MODAL_DEPLOY.md).
    """
    raw = os.environ.get("COUNTONCE_ALLOWED_ORIGINS", "")
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()] or ["*"]


def build_app(get_models: Any) -> Any:
    """FastAPI app: ``POST /`` (the count) and ``GET /health``, with CORS for browser callers."""
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware

    web = FastAPI(title="CountOnce worker")
    web.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins(),
        allow_methods=["POST", "GET", "OPTIONS"],
        allow_headers=["content-type", "authorization", "x-invite-code"],
        max_age=600,
    )

    @web.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @web.post("/")
    def count(payload: dict[str, Any], request: Request) -> dict[str, Any]:
        check_content_length(request.headers.get("content-length"))
        check_invite(request.headers.get("x-invite-code"))
        return count_payload(payload, request.headers.get("authorization"), get_models())

    return web


@app.cls(
    image=image,
    gpu=GPU,
    volumes={HF_CACHE: hf_cache},
    secrets=SECRETS,
    min_containers=0,  # nothing stays warm: $0 while idle (raising this bills 24/7)
    scaledown_window=SCALEDOWN_S,  # seconds idle before scaling to zero
    timeout=900,  # per-request ceiling, so a stuck job cannot bill indefinitely
    max_containers=MAX_CONTAINERS,  # hard cap on parallel GPUs (cost-rate ceiling)
)
@modal.concurrent(max_inputs=MAX_CONCURRENT_JOBS)
class Worker:
    @modal.enter()
    def load(self) -> None:
        """Load both models once per container; weights come from the persistent volume."""
        from countonce.config import Config
        from countonce.pipeline import build_detector, build_reconstructor

        base = Config()
        self.detector = build_detector(base)
        self.reconstructor = build_reconstructor(base)
        hf_cache.commit()  # persist weights downloaded on the first cold start

    @modal.asgi_app()
    def web(self):
        """ASGI app with CORS so a browser on the Vercel origin can POST to it directly."""
        return build_app(lambda: (self.detector, self.reconstructor))
