"""SAM 3 video tracking baseline (queue Q7): count unique SAM 3 tracks over an ordered photo set.

SAM 3 (Meta, "Segment Anything with Concepts"; HF ``facebook/sam3``) has a video mode that
detects every instance of a noun phrase on each frame and carries identities across frames with
its SAM 2-style memory tracker. Fed the same ordered photos a CountOnce run gets, the number of
distinct object ids it outputs is a counting baseline: "why not just run a modern video
tracker?". It is a baseline only, never the CountOnce method.

Unlike ``bench.baselines.tracking`` (ByteTrack on CountOnce's own cached detections), this
baseline brings its own detector: SAM 3 detects and tracks in one model, so it does not see the
CountGD++ boxes. Everything is frozen: the ``Sam3VideoConfig`` defaults shipped with the
checkpoint (detection score 0.5, new-track score 0.7, hot-start delay 15 frames, ...) and one text
prompt per scene. Nothing is tuned.

The count is the number of distinct object ids in the processor's per-frame outputs
(``Sam3VideoProcessor.postprocess_outputs``: ids with an empty mask, suppressed ids and ids the
hot-start heuristic removed are already dropped there), unioned over all frames
(:func:`unique_ids`). Photos are downscaled to ``max_side`` (default 1008, SAM 3's input size)
before they enter the session. The model resizes every frame to 1008 x 1008 anyway, so this
only avoids holding 6000 x 4000 frames and upsampling every mask to full resolution, which
does not fit on the 8 GB card.

Three fixes to transformers' SAM 3 video code are installed on load
(:func:`patch_transformers_sam3_video`). None of them changes a mask, score or id. (1) Detection
NMS always runs: without the optional ``kernels`` package the stock code skips it and keeps every
detection above the score threshold. (2) Mask IoU is one matrix product instead of an
(N, M, H*W) broadcast. (3) The tracker encodes memories 16 objects at a time. Model weights run in
bfloat16 and the per-object tracker state lives on the CPU. With these fixes a 20-frame dense
orchard sequence still reaches 200+ live tracks and can run out of the 8 GB, so a caller can set
a wall-clock cap (``deadline_s``). Hole filling and sprinkle removal, which also come from
``kernels``, stay off. They only touch small mask fragments.

Weights are gated under the SAM License (``docs/MODEL_CARD.md``). torch and transformers are
imported only inside :meth:`Sam3VideoCounter._load` and :meth:`Sam3VideoCounter.count`.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SAM3_MODEL_ID = "facebook/sam3"
MAX_SIDE = 1008
DTYPES = ("float32", "bfloat16", "float16")


class UnitTimeout(RuntimeError):
    """A sequence ran past its wall-clock cap (``Sam3VideoCounter.count(deadline_s=...)``)."""


@dataclass
class Sam3VideoCount:
    """One sequence: the count plus what produced it."""

    count: int
    ids_per_frame: list[list[int]]
    n_hotstart_removed: int = 0
    n_ids_ever: int = 0  # every id the tracker created, before any output filter
    seconds: float = 0.0
    peak_vram_mb: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def unique_ids(ids_per_frame: Iterable[Iterable[int]]) -> int:
    """Distinct object ids over all frames (ids < 0 are never counted)."""
    return len({int(i) for frame in ids_per_frame for i in frame if int(i) >= 0})


def greedy_nms(ious: Any, probs: Any, iou_threshold: float) -> Any:
    """Greedy NMS on a precomputed IoU matrix: indices kept, in descending score order.

    A detection is dropped when its IoU with an already kept, higher-scoring one is above
    ``iou_threshold``. This is what ``cv_utils.generic_nms(..., use_iou_matrix=True)`` computes in
    the optional ``kernels`` package that transformers uses for SAM 3 video.
    """
    import torch

    order = torch.argsort(probs, descending=True, stable=True)
    sub = (ious[order][:, order] > iou_threshold).cpu()
    suppressed = torch.zeros(len(order), dtype=torch.bool)
    kept: list[int] = []
    for i in range(len(order)):
        if suppressed[i]:
            continue
        kept.append(int(order[i]))
        suppressed |= sub[i]
    return torch.tensor(kept, dtype=torch.long, device=probs.device)


def mask_iou(pred_masks: Any, gt_masks: Any) -> Any:
    """(N, M) IoU of binary masks (N, H, W) and (M, H, W), as one matrix product.

    Drop-in for ``transformers...modeling_sam3_video.mask_iou``, which broadcasts an
    (N, M, H*W) boolean tensor: about 3 GB at 200 x 200 masks of 288 x 288, more than the 8 GB card
    has once tracks pile up. Same result (intersection / union, union clamped to 1).
    """
    a = pred_masks.flatten(1).float()
    b = gt_masks.flatten(1).float()
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    return inter / union.clamp(min=1)


def nms_masks(pred_probs: Any, pred_masks: Any, prob_threshold: float, iou_threshold: float) -> Any:
    """Drop-in for ``transformers...modeling_sam3_video.nms_masks`` that always runs NMS.

    The stock function skips NMS (keeps every detection above ``prob_threshold``) when the
    optional ``kernels`` package is missing, which would let duplicate detections start duplicate
    tracks. Same maths here: score prefilter, mask IoU, greedy NMS. Returns the (num_det,) bool
    keep mask.
    """
    import torch

    is_valid = pred_probs > prob_threshold
    if int(is_valid.sum()) == 0:
        return is_valid
    masks = pred_masks[is_valid] > 0
    kept = greedy_nms(mask_iou(masks, masks), pred_probs[is_valid], iou_threshold)
    valid_inds = torch.where(is_valid, is_valid.cumsum(dim=0) - 1, -1)
    return torch.isin(valid_inds, kept)


OBJ_CHUNK = 16  # objects per memory-encoding call (memory only; the result is the same)


def chunked_encode_new_memory(orig: Any, chunk: int = OBJ_CHUNK) -> Any:
    """Wrap ``Sam3TrackerVideoModel._encode_new_memory`` to encode ``chunk`` objects at a time.

    The tracker encodes the memory of every live object of a frame in one batch: it resizes each
    object's 1008 x 1008 mask, then its memory fuser expands to 1024 channels at 72 x 72 (about
    10 MB per object in bfloat16). With 100+ fruit tracks one call asks for more than 1 GB at
    once and the 8 GB card runs out. Every step works on each object separately (mask resize,
    convolutions, per-sample channel norms, the no-object embedding; the position encoding
    depends only on the shape), so encoding in chunks and concatenating along the object axis
    gives the same output. The frame's features come either per object or once (batch 1) and
    broadcast; in the second case every chunk shares them.
    """

    def encode(
        self: Any,
        current_vision_feats: Any,
        pred_masks_high_res: Any,
        object_score_logits: Any,
        is_mask_from_pts: bool,
    ) -> Any:
        import torch

        n = pred_masks_high_res.shape[0]
        if n <= chunk:
            return orig(self, current_vision_feats, pred_masks_high_res, object_score_logits,
                        is_mask_from_pts)  # fmt: skip
        shared = current_vision_feats.shape[1] == 1
        feats, pos = [], []
        for i in range(0, n, chunk):
            vf = current_vision_feats if shared else current_vision_feats[:, i : i + chunk]
            f, p = orig(self, vf, pred_masks_high_res[i : i + chunk],
                        object_score_logits[i : i + chunk], is_mask_from_pts)  # fmt: skip
            feats.append(f)
            pos.append(p)
        return torch.cat(feats, dim=1), torch.cat(pos, dim=1)  # (HW, N, C)

    encode._countonce_chunked = True  # type: ignore[attr-defined]
    return encode


def patch_transformers_sam3_video() -> None:
    """Install the memory fixes above into transformers' SAM 3 video modules (idempotent).

    ``nms_masks`` and ``mask_iou`` are replaced in ``modeling_sam3_video``, and the tracker
    encodes memories in object chunks. None of them changes a mask, score or id.
    """
    from transformers.models.sam3_tracker_video import modeling_sam3_tracker_video as t
    from transformers.models.sam3_video import modeling_sam3_video as m

    m.nms_masks = nms_masks
    m.mask_iou = mask_iou
    model = t.Sam3TrackerVideoModel
    if not getattr(model._encode_new_memory, "_countonce_chunked", False):
        model._encode_new_memory = chunked_encode_new_memory(model._encode_new_memory)  # type: ignore[method-assign]


def load_frame(path: str | Path, max_side: int = MAX_SIDE) -> Any:
    """RGB PIL image, downscaled (Lanczos) so the longer side is at most ``max_side``."""
    from PIL import Image

    with Image.open(path) as im:
        img = im.convert("RGB")
    w, h = img.size
    s = max_side / max(w, h)
    if s < 1.0:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
    return img


class Sam3VideoCounter:
    """Text-prompted SAM 3 video tracking over an ordered photo list; returns the track count."""

    name = "sam3_video"

    def __init__(
        self,
        model_id: str = SAM3_MODEL_ID,
        revision: str | None = None,
        device: str = "cuda",
        dtype: str = "float32",
        max_side: int = MAX_SIDE,
    ) -> None:
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}, got {dtype!r}")
        if max_side < 64:
            raise ValueError("max_side must be >= 64")
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.dtype = dtype
        self.max_side = max_side
        self._model: Any = None
        self._processor: Any = None

    @property
    def version(self) -> str:
        from countonce.detect.groundingdino import cached_revision

        rev = self.revision or cached_revision(self.model_id)
        if rev is None and self._model is not None:
            rev = getattr(getattr(self._model, "config", None), "_commit_hash", None)
        return f"hf:{self.model_id}@{rev or 'unresolved'}"

    def config(self) -> dict[str, Any]:
        return {"model": self.name, "dtype": self.dtype, "max_side": self.max_side}

    def tracker_config(self) -> dict[str, Any]:
        """The frozen ``Sam3VideoConfig`` thresholds actually in effect (after loading)."""
        cfg = self._load().config
        keys = (
            "score_threshold_detection",
            "new_det_thresh",
            "det_nms_thresh",
            "assoc_iou_thresh",
            "trk_assoc_iou_thresh",
            "hotstart_delay",
            "hotstart_unmatch_thresh",
            "hotstart_dup_thresh",
            "max_trk_keep_alive",
            "max_num_objects",
        )
        return {k: getattr(cfg, k) for k in keys if hasattr(cfg, k)}

    def _load(self) -> Any:
        """Load processor and model once (needs the gated weights; not exercised in unit tests)."""
        if self._model is not None:
            return self._model
        import torch
        from transformers import Sam3VideoModel, Sam3VideoProcessor

        from countonce.detect._grounding import ModelUnavailableError
        from countonce.detect.groundingdino import cached_revision

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        rev = self.revision or cached_revision(self.model_id)
        kw: dict[str, Any] = {} if rev is None else {"revision": rev}
        try:
            self._processor = Sam3VideoProcessor.from_pretrained(self.model_id, **kw)
            model = Sam3VideoModel.from_pretrained(self.model_id, **kw)
        except OSError as e:  # gated repo without access, no auth, or no network and no cache
            raise ModelUnavailableError(
                f"cannot load {self.model_id} (video): {e}. Accept the SAM License on the model "
                "page and run `hf auth login`; see docs/MODEL_CARD.md"
            ) from e
        patch_transformers_sam3_video()
        self._model = model.to(self.device, dtype=getattr(torch, self.dtype)).eval()  # type: ignore[arg-type]
        return self._model

    def count(
        self, paths: Sequence[str | Path], prompt: str, deadline_s: float | None = None
    ) -> Sam3VideoCount:
        """Track ``prompt`` through ``paths`` in the given order and count the distinct ids.

        ``deadline_s`` caps the wall clock from the start of the session: the frame loop raises
        :class:`UnitTimeout` before the first frame that starts past it.
        """
        if not prompt.strip():
            raise ValueError("sam3_video needs a non-empty text prompt")
        if not paths:
            return Sam3VideoCount(count=0, ids_per_frame=[])
        import torch

        model = self._load()
        frames = [load_frame(p, self.max_side) for p in paths]
        if len({f.size for f in frames}) != 1:
            raise ValueError(
                f"all frames of a sequence must share one size, got {[f.size for f in frames]}"
            )
        cuda = str(self.device).startswith("cuda") and torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        session = self._processor.init_video_session(
            video=frames,
            inference_device=self.device,
            inference_state_device="cpu",
            processing_device="cpu",
            video_storage_device="cpu",
            dtype=getattr(torch, self.dtype),
        )
        session = self._processor.add_text_prompt(session, prompt.strip())
        live: list[int] = []
        inner = model.forward

        def forward(*args: Any, **kw: Any) -> Any:
            if deadline_s is not None and time.perf_counter() - t0 > deadline_s:
                msg = f"over {deadline_s:g} s after {len(live)} of {len(frames)} frames"
                raise UnitTimeout(msg)
            out = inner(*args, **kw)
            live.append(len(out.object_ids))
            return out

        model.forward = forward  # instance attribute; nn.Module.__call__ dispatches to it
        by_frame: dict[int, list[int]] = {}
        try:
            with torch.inference_mode():
                for out in model.propagate_in_video_iterator(inference_session=session):
                    pp = self._processor.postprocess_outputs(session, out)
                    by_frame[int(out.frame_idx)] = [int(i) for i in pp["object_ids"].tolist()]
        finally:
            del model.forward
        if sorted(by_frame) != list(range(len(frames))):
            raise RuntimeError(
                f"propagation yielded frames {sorted(by_frame)} for {len(frames)} frames"
            )
        ids = [by_frame[i] for i in range(len(frames))]
        seconds = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        removed = set(getattr(session, "hotstart_removed_obj_ids", set()) or set())
        max_id = int(getattr(session, "max_obj_id", -1))
        return Sam3VideoCount(
            count=unique_ids(ids),
            ids_per_frame=ids,
            n_hotstart_removed=len(removed),
            n_ids_ever=max_id + 1,
            seconds=seconds,
            peak_vram_mb=peak,
            extra={"frame_wh": list(frames[0].size), "max_live_tracks": max(live, default=0)},
        )
