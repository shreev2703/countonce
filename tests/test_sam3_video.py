"""SAM 3 video tracking baseline (Q7) with a fake model and processor (no weights, no GPU)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from bench import sam3_video_q7 as q7
from bench.baselines import sam3_video as sv

torch = pytest.importorskip("torch")


def test_unique_ids_unions_frames_and_ignores_negative() -> None:
    assert sv.unique_ids([[0, 1], [1, 2], [], [-1, 2]]) == 3
    assert sv.unique_ids([]) == 0


def _reference_mask_iou(a: Any, b: Any) -> Any:
    """transformers' original broadcast version."""
    n, h, w = a.shape
    m = b.shape[0]
    pa, pb = a.view(n, 1, h * w), b.view(1, m, h * w)
    inter = (pa & pb).sum(2).float()
    union = (pa | pb).sum(2).float()
    return inter / union.clamp(min=1)


def test_mask_iou_matches_the_broadcast_reference() -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.rand(7, 12, 10, generator=g) > 0.6
    b = torch.rand(5, 12, 10, generator=g) > 0.6
    b[0] = False  # empty mask: union clamped to 1
    assert torch.allclose(sv.mask_iou(a, b), _reference_mask_iou(a, b))


def test_greedy_nms_keeps_best_and_drops_overlaps() -> None:
    ious = torch.tensor([[1.0, 0.9, 0.0], [0.9, 1.0, 0.05], [0.0, 0.05, 1.0]])
    probs = torch.tensor([0.6, 0.8, 0.7])
    kept = sv.greedy_nms(ious, probs, 0.1).tolist()
    assert kept == [1, 2]  # 1 suppresses 0; 2 overlaps 1 only by 0.05


def test_nms_masks_prefilters_and_suppresses_duplicates() -> None:
    masks = torch.full((4, 8, 8), -1.0)
    masks[0, :4, :4] = 1.0
    masks[1, :4, :4] = 1.0  # duplicate of 0, lower score
    masks[2, 4:, 4:] = 1.0
    masks[3, 4:, :4] = 1.0  # below the score threshold
    probs = torch.tensor([0.9, 0.8, 0.7, 0.3])
    keep = sv.nms_masks(probs, masks, prob_threshold=0.5, iou_threshold=0.1)
    assert keep.tolist() == [True, False, True, False]
    none = sv.nms_masks(probs, masks, prob_threshold=0.95, iou_threshold=0.1)
    assert not none.any()


def _fake_encode(self: Any, feats: Any, masks: Any, scores: Any, from_pts: bool) -> Any:
    """Per-object op with the real shapes: feats (HW, B|1, C), masks (B, 1, H, W)."""
    b = masks.shape[0]
    per_obj = masks.flatten(1).mean(1)  # (B,)
    f = feats.expand(-1, b, -1) * per_obj[None, :, None] + scores.view(1, b, 1)
    pos = torch.ones(feats.shape[0], b, 2)
    return f, pos


@pytest.mark.parametrize("shared", [True, False])
def test_chunked_encode_matches_one_batch(shared: bool) -> None:
    g = torch.Generator().manual_seed(1)
    n = 37
    feats = torch.rand(6, 1 if shared else n, 4, generator=g)
    masks = torch.rand(n, 1, 5, 5, generator=g)
    scores = torch.rand(n, 1, generator=g)
    whole = _fake_encode(None, feats, masks, scores, False)
    enc = sv.chunked_encode_new_memory(_fake_encode, chunk=8)
    parts = enc(None, feats, masks, scores, False)
    assert torch.allclose(parts[0], whole[0]) and torch.equal(parts[1], whole[1])
    small = enc(None, feats[:, :3] if not shared else feats, masks[:3], scores[:3], False)
    assert small[0].shape[1] == 3


class FakeSession:
    def __init__(self, n_frames: int) -> None:
        self.n_frames = n_frames
        self.hotstart_removed_obj_ids = {9}
        self.max_obj_id = 9
        self.prompt: str | None = None


class FakeProcessor:
    def __init__(self) -> None:
        self.init_kwargs: dict[str, Any] = {}

    def init_video_session(self, video: list[Any], **kw: Any) -> FakeSession:
        self.init_kwargs = kw
        return FakeSession(len(video))

    def add_text_prompt(self, session: FakeSession, text: str) -> FakeSession:
        session.prompt = text
        return session

    def postprocess_outputs(self, session: FakeSession, out: Any) -> dict[str, Any]:
        return {"object_ids": torch.tensor(out.object_ids, dtype=torch.int64)}


class FakeModel:
    """Yields frames in order; ids per frame from a table; ``forward`` is what the loop calls."""

    def __init__(self, ids: list[list[int]], sleep_s: float = 0.0) -> None:
        self.ids = ids
        self.sleep_s = sleep_s
        self.config = SimpleNamespace(score_threshold_detection=0.5, new_det_thresh=0.7)

    def forward(self, inference_session: FakeSession, frame_idx: int) -> Any:
        import time

        time.sleep(self.sleep_s)
        return SimpleNamespace(frame_idx=frame_idx, object_ids=self.ids[frame_idx])

    def __call__(self, **kw: Any) -> Any:
        return self.forward(**kw)

    def propagate_in_video_iterator(self, inference_session: FakeSession) -> Any:
        buf = [self(inference_session=inference_session, frame_idx=i)
               for i in range(inference_session.n_frames)]  # fmt: skip
        yield from buf  # all at the end, like the hot-start buffer on short sequences


def _frames(tmp_path: Path, n: int, size: tuple[int, int] = (300, 200)) -> list[Path]:
    from PIL import Image

    out = []
    for i in range(n):
        p = tmp_path / f"{i:05d}.png"
        Image.new("RGB", size, (i * 20, 0, 0)).save(p)
        out.append(p)
    return out


def _counter(model: FakeModel) -> sv.Sam3VideoCounter:
    c = sv.Sam3VideoCounter(device="cpu", dtype="bfloat16", max_side=128)
    c._model, c._processor = model, FakeProcessor()
    return c


def test_count_unions_ids_over_frames(tmp_path: Path) -> None:
    model = FakeModel([[0, 1], [1, 2, 3], [3]])
    c = _counter(model)
    res = c.count(_frames(tmp_path, 3), " apple ")
    assert res.count == 4
    assert res.ids_per_frame == [[0, 1], [1, 2, 3], [3]]
    assert res.n_hotstart_removed == 1 and res.n_ids_ever == 10
    assert res.extra["frame_wh"] == [128, 85]  # downscaled to max_side
    assert res.extra["max_live_tracks"] == 3
    assert c._processor.init_kwargs["inference_state_device"] == "cpu"
    assert "forward" not in vars(model)  # the deadline wrapper is removed again
    assert c.tracker_config()["score_threshold_detection"] == 0.5


def test_count_deadline_raises_unit_timeout(tmp_path: Path) -> None:
    c = _counter(FakeModel([[0]] * 4, sleep_s=0.05))
    with pytest.raises(sv.UnitTimeout):
        c.count(_frames(tmp_path, 4), "apple", deadline_s=0.08)


def test_count_rejects_empty_prompt_and_mixed_sizes(tmp_path: Path) -> None:
    c = _counter(FakeModel([[0], [0]]))
    with pytest.raises(ValueError):
        c.count(_frames(tmp_path, 1), "  ")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = _frames(tmp_path / "a", 1)
    b = _frames(tmp_path / "b", 1, (100, 100))
    with pytest.raises(ValueError):
        c.count([a[0], b[0]], "apple")
    assert c.count([], "apple").count == 0


def test_load_frame_keeps_small_images(tmp_path: Path) -> None:
    (p,) = _frames(tmp_path, 1, (64, 32))
    assert sv.load_frame(p, 1008).size == (64, 32)


# --- harness bookkeeping ---


def test_pending_skips_final_statuses_and_retries_errors() -> None:
    units = [
        {"unit": q7.unit_id(s, k, "even"), "k": k, "order": o}
        for o, s in enumerate(["a", "b"])
        for k in (20, 3)
    ]
    rows = [
        {"unit": "a|k3|even", "status": "ok"},
        {"unit": "b|k3|even", "status": "error"},
        {"unit": "a|k20|even", "status": "error"},
        {"unit": "a|k20|even", "status": "oom"},
    ]
    todo = [u["unit"] for u in q7.pending(units, rows)]
    assert todo == ["b|k3|even", "b|k20|even"]


def test_fits_budget() -> None:
    assert q7.fits(20, 30.0, 570.0, 510.0)
    assert not q7.fits(20, 61.0, 570.0, 510.0)
    assert q7.fits(3, 400.0, 570.0, 510.0)


def test_unit_alarm_interrupts_a_long_step() -> None:
    import time

    t0 = time.perf_counter()
    with pytest.raises(sv.UnitTimeout), q7.unit_alarm(0.1):
        while True:
            time.sleep(0.01)
    assert time.perf_counter() - t0 < 1.0
    with q7.unit_alarm(5.0):  # disarmed on exit
        pass
    time.sleep(0.01)


def test_classify_child_failures() -> None:
    drv = "terminate called after 'c10::AcceleratorError'\n  what():  CUDA error: out of memory"
    assert q7.classify_child(drv, timed_out=False) == "oom"
    assert q7.classify_child("", timed_out=True) == "timeout"
    assert q7.classify_child("Traceback ... KeyError: 'x'", timed_out=False) == "error"
    assert q7.classify_child(drv, timed_out=True) == "oom"  # hung after the abort
    assert q7.is_oom("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1 GiB")


def test_est_s_uses_observed_timings() -> None:
    rows = [
        {"status": "ok", "n_views": "10", "seconds": "40"},
        {"status": "ok", "n_views": "10", "seconds": "60"},
        {"status": "oom", "n_views": "10", "seconds": "500"},
    ]
    assert q7.est_s(10, rows) == 1.5 * 60 + 15
    assert q7.est_s(20, rows) == q7.EST_S[20]
    assert q7.fits(10, 400.0, 570.0, 510.0, q7.est_s(10, rows))


def test_append_and_read_rows(tmp_path: Path) -> None:
    p = tmp_path / "runs.csv"
    q7.append_row({"unit": "a|k3|even", "status": "ok", "pred": 5}, p)
    q7.append_row({"unit": "a|k3|even", "status": "oom"}, p)
    rows = q7.read_rows(p)
    assert [r["status"] for r in rows] == ["ok", "oom"]
    assert q7.latest_by_unit(rows)["a|k3|even"]["status"] == "oom"


def test_paired_advantage_on_shared_scenes() -> None:
    a = {"s1": 0.1, "s2": 0.2, "s3": 0.3}
    b = {"s1": 0.5, "s2": 0.1, "s4": 0.9}
    out = q7.paired(a, b, n_boot=200, seed=0)
    assert out["n_scenes"] == 2 and out["scenes_a_better"] == 1
    assert np.isclose(out["mean_advantage"], ((0.5 - 0.1) + (0.1 - 0.2)) / 2)
    assert q7.paired(a, {}, 10, 0) == {"n_scenes": 0}


def test_spec_is_registered_protocol() -> None:
    sp = q7.spec()
    assert sp["protocol"] == "sam3_video_q7"
    assert sp["samples"] == ["even"] and sp["views"] == [3, 5, 10, 20]
    assert sp["model"]["dtype"] == "bfloat16" and sp["unit_cap_s"] == 510
