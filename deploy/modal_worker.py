"""CountOnce serverless GPU worker on Modal (scale-to-zero).

    modal deploy deploy/modal_worker.py

POST JSON to the printed ``web`` URL (CORS-enabled; ``GET /health`` for a ping):

    {"images": ["https://.../a.jpg", ...],      # or "frames_b64": ["<base64 jpeg>", ...]
     "prompt": "red apples", "assoc": "v2"}

and receive the standard ``result.json`` payload (``CountResult.to_dict()``). Weights
(facebook/VGGT-1B, IDEA-Research/grounding-dino-tiny) are cached in a Modal Volume so cold starts
after the first one do not re-download them. See deploy/MODAL_DEPLOY.md.
"""

from __future__ import annotations

import base64
import binascii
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
GPU = "L4"  # A10G also works; both fit VGGT-1B at the default 32-frame cap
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
# Optional bearer token: `modal secret create countonce-worker-token WORKER_TOKEN=...` and deploy
# with COUNTONCE_REQUIRE_TOKEN=1 (docs: deploy/MODAL_DEPLOY.md). Without it the endpoint is open.
SECRETS = (
    [modal.Secret.from_name("countonce-worker-token")]
    if os.environ.get("COUNTONCE_REQUIRE_TOKEN") == "1"
    else []
)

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
            "COUNTONCE_ALLOWED_ORIGINS": os.environ.get("COUNTONCE_ALLOWED_ORIGINS", ""),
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


def count_payload(
    payload: Any, authorization: str | None, models: tuple[Any, Any]
) -> dict[str, Any]:
    """Validate the request, run the pipeline, return the result.json payload."""
    from countonce.config import Config
    from countonce.ingest.privacy import upload_privacy_options
    from countonce.pipeline import run

    token = os.environ.get("WORKER_TOKEN")
    if token and authorization != f"Bearer {token}":
        raise HTTPException(status_code=401, detail="missing or invalid bearer token")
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
        allow_headers=["content-type", "authorization"],
        max_age=600,
    )

    @web.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @web.post("/")
    def count(payload: dict[str, Any], request: Request) -> dict[str, Any]:
        check_content_length(request.headers.get("content-length"))
        return count_payload(payload, request.headers.get("authorization"), get_models())

    return web


@app.cls(
    image=image,
    gpu=GPU,
    volumes={HF_CACHE: hf_cache},
    secrets=SECRETS,
    scaledown_window=120,  # seconds idle before scaling to zero
    timeout=900,
    max_containers=MAX_CONTAINERS,  # hard cap on parallel GPUs (cost ceiling)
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
