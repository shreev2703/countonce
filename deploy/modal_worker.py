"""CountOnce serverless GPU worker on Modal (scale-to-zero).

    modal deploy deploy/modal_worker.py

POST JSON to the printed ``count`` URL:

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
MAX_IMAGES = 64
MAX_IMAGE_BYTES = 25 * 1024 * 1024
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
    .env({"HF_HOME": HF_CACHE})
    # The countonce package from this checkout (it is not published to PyPI).
    .add_local_python_source("countonce")
)
hf_cache = modal.Volume.from_name("countonce-hf-cache", create_if_missing=True)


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
        raise ValueError("send exactly one of 'images' (URLs) or 'frames_b64'")
    items = urls or frames
    if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
        raise ValueError("'images' / 'frames_b64' must be a list of strings")
    if not 2 <= len(items) <= MAX_IMAGES:
        raise ValueError(f"need between 2 and {MAX_IMAGES} images, got {len(items)}")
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
                raise ValueError(f"frames_b64[{i}] is not valid base64") from exc
            path = dest / f"{i:04d}.jpg"
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError(f"image {i} exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB")
        path.write_bytes(data)
        paths.append(path)
    return paths


@app.cls(
    image=image,
    gpu=GPU,
    volumes={HF_CACHE: hf_cache},
    secrets=SECRETS,
    scaledown_window=120,  # seconds idle before scaling to zero
    timeout=900,
)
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

    @modal.fastapi_endpoint(method="POST")
    def count(self, payload: dict[str, Any], request: Request) -> dict[str, Any]:
        """Run the CountOnce pipeline on the posted images and return the result.json payload."""
        from countonce.config import Config
        from countonce.pipeline import run

        token = os.environ.get("WORKER_TOKEN")
        if token and request.headers.get("authorization") != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="missing or invalid bearer token")
        prompt = payload.get("prompt")
        assoc = payload.get("assoc", "v2")
        if not isinstance(prompt, str) or not prompt.strip():
            raise HTTPException(status_code=422, detail="'prompt' is required")
        if assoc not in ASSOCS:
            raise HTTPException(status_code=422, detail=f"'assoc' must be one of {ASSOCS}")
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "in").mkdir()
            try:
                inputs = materialize_inputs(payload, root / "in")
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            config = Config(assoc=assoc, out_dir=root / "out")
            result = run(
                inputs,
                prompt.strip(),
                config,
                detector=self.detector,
                reconstructor=self.reconstructor,
                export=False,
            )
            return result.to_dict()
