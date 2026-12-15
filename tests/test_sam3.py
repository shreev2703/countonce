"""SAM 3 adapter with a fake processor and model (no download, no gated weights)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from countonce.config import Config
from countonce.detect import sam3
from countonce.detect.base import Detector, Exemplar, filter_by_score
from countonce.detect.cache import detection_cache_key
from countonce.pipeline import build_detector
from countonce.types import Frame

torch = pytest.importorskip("torch")

W, H = 40, 20


class _Inputs(dict):  # type: ignore[type-arg]
    def to(self, _device: str) -> _Inputs:
        return self


class FakeProcessor:
    """Records every call's prompts; pixel values are a dummy tensor."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kw: Any) -> _Inputs:
        self.calls.append(kw)
        return _Inputs(pixel_values=torch.zeros(1, 3, 4, 4))


class FakeModel:
    """Emits raw ``Sam3Model``-shaped outputs for scripted instances of the last text prompt.

    ``by_phrase`` maps phrase -> [(x0, y0, x1, y1, score)] in frame pixels. Masks are box-filled
    logits at frame size (so upsampling is the identity), plus one empty padding query.
    """

    def __init__(self, proc: FakeProcessor, by_phrase: dict[Any, list[tuple[Any, ...]]]) -> None:
        self.proc, self.by_phrase = proc, by_phrase

    def __call__(self, **_kw: Any) -> SimpleNamespace:
        rows = [*self.by_phrase.get(self.proc.calls[-1].get("text"), []), (0, 0, 1, 1, 1e-6)]
        s = torch.tensor([r[4] for r in rows], dtype=torch.float64)
        boxes = torch.tensor([r[:4] for r in rows], dtype=torch.float32)
        boxes = boxes / torch.tensor([W, H, W, H], dtype=torch.float32)
        masks = torch.full((len(rows), H, W), -10.0)
        for i, (x0, y0, x1, y1, _s) in enumerate(rows[:-1]):
            masks[i, int(y0) : int(y1), int(x0) : int(x1)] = 10.0
        return SimpleNamespace(
            pred_logits=torch.logit(s).float()[None],
            pred_boxes=boxes[None],
            pred_masks=masks[None],
            presence_logits=torch.tensor([[30.0]]),
        )


def _frame(tmp_path: Path, fid: int = 3, sha: str = "abc") -> Frame:
    from PIL import Image

    p = tmp_path / f"f{fid}.png"
    Image.new("RGB", (W, H)).save(p)
    return Frame(id=fid, path=p, width=W, height=H, sha256=sha)


def _det(
    by_phrase: dict[Any, list[tuple[Any, ...]]], **kw: Any
) -> tuple[sam3.Sam3Detector, FakeProcessor]:
    d = sam3.Sam3Detector(device="cpu", revision="deadbeef", **kw)
    proc = FakeProcessor()
    d._processor = proc
    d._model = FakeModel(proc, by_phrase)
    return d, proc


def test_conforms_to_protocol_and_builds_lazily() -> None:
    det = build_detector(Config(detector="sam3", cache_dir=None))
    assert isinstance(det, sam3.Sam3Detector) and isinstance(det, Detector)
    assert det._model is None  # nothing loaded until detect
    assert det.name == "sam3" and det.supports_exemplars and not det.supports_negatives
    assert _det({})[0].version == "hf:facebook/sam3@deadbeef"


def test_noun_phrases() -> None:
    assert sam3.noun_phrases("Apple .") == ["apple"]
    assert sam3.noun_phrases("apple . red pear .") == ["apple", "red pear"]
    assert sam3.noun_phrases("  ") == []


def test_text_prompt_maps_to_boxes_masks_scores(tmp_path: Path) -> None:
    det, proc = _det(
        {"apple": [(2, 3, 10, 9, 0.9), (20, 5, 45, 15, 0.4), (0, 0, 5, 5, 0.01)]}, floor=0.05
    )
    f = _frame(tmp_path)
    dets = det.detect([f], "Apple .")
    assert proc.calls[0]["text"] == "apple" and "input_boxes" not in proc.calls[0]
    assert [d.id for d in dets] == ["3:0", "3:1"]  # 0.01 is under the floor
    assert dets[0].score == pytest.approx(0.9) and dets[0].label == "apple"
    assert dets[0].box_xyxy is not None and dets[1].box_xyxy is not None
    np.testing.assert_allclose(dets[0].box_xyxy, [2, 3, 10, 9])
    np.testing.assert_allclose(dets[1].box_xyxy, [20, 5, 40, 15])  # clipped to the frame
    m = dets[0].mask
    assert m is not None and m.dtype == bool and m.shape == (H, W) and m.sum() == 8 * 6
    assert len(filter_by_score(dets, 0.5)) == 1


def test_return_masks_off(tmp_path: Path) -> None:
    det, _ = _det({"apple": [(2, 3, 10, 9, 0.9)]}, return_masks=False)
    (d,) = det.detect([_frame(tmp_path)], "apple")
    assert d.mask is None and d.box_xyxy is not None


def test_exemplar_boxes_only_prompt_their_own_frame(tmp_path: Path) -> None:
    f3, f4 = _frame(tmp_path, 3, "s3"), _frame(tmp_path, 4, "s4")
    neg = [{"box": [30, 2, 38, 10], "sha256": "s3"}, {"box": [1, 1, 4, 4], "frame_id": 9}]
    det, proc = _det({"apple": [(2, 3, 10, 9, 0.9)]}, negative_exemplars=neg)
    ex = [Exemplar(3, (2.0, 3.0, 10.0, 9.0), f3.path, "s3")]
    det.detect([f3, f4], "apple", ex)
    assert proc.calls[0]["input_boxes"] == [[[2.0, 3.0, 10.0, 9.0], [30.0, 2.0, 38.0, 10.0]]]
    assert proc.calls[0]["input_boxes_labels"] == [[1, 0]]
    assert "input_boxes" not in proc.calls[1]  # f4: text only
    assert [p["positive_boxes"] for p in det.last_prompting] == [1, 0]
    assert [p["negative_boxes"] for p in det.last_prompting] == [1, 0]


def test_sha_beats_frame_id_when_matching_boxes(tmp_path: Path) -> None:
    det, proc = _det({})
    f = _frame(tmp_path, 3, "s3")
    det.detect([f], "apple", [Exemplar(3, (1, 1, 5, 5), None, "other")])
    assert "input_boxes" not in proc.calls[0]  # same frame_id, different photo


def test_exemplar_only_frame_runs_visual_prompt(tmp_path: Path) -> None:
    det, proc = _det({None: [(2, 3, 10, 9, 0.8)]})
    f = _frame(tmp_path, 3, "s3")
    dets = det.detect([f], "", [Exemplar(3, (2, 3, 10, 9), f.path, "s3")])
    assert "text" not in proc.calls[0] and proc.calls[0]["input_boxes_labels"] == [[1]]
    assert len(dets) == 1 and dets[0].label is None


def test_no_prompt_for_a_frame_raises(tmp_path: Path) -> None:
    f3, f4 = _frame(tmp_path, 3, "s3"), _frame(tmp_path, 4, "s4")
    det, _ = _det({}, negative_exemplars=[{"box": [1, 1, 4, 4], "frame_id": 4}])
    with pytest.raises(ValueError, match="frame 4"):
        det.detect([f3, f4], "", [Exemplar(3, (1, 1, 5, 5), f3.path, "s3")])


def test_multi_phrase_union_is_nms_merged(tmp_path: Path) -> None:
    det, proc = _det(
        {"apple": [(2, 3, 10, 9, 0.9)], "pear": [(2, 3, 10, 9, 0.6), (20, 2, 30, 12, 0.7)]}
    )
    dets = det.detect([_frame(tmp_path)], "apple . pear")
    assert [c["text"] for c in proc.calls] == ["apple", "pear"]
    assert sorted((d.label, round(d.score, 1)) for d in dets) == [("apple", 0.9), ("pear", 0.7)]


def test_config_is_cache_key_and_validates(tmp_path: Path) -> None:
    f = _frame(tmp_path)
    a, b = sam3.Sam3Detector(floor=0.05), sam3.Sam3Detector(floor=0.1)
    neg = sam3.Sam3Detector(negative_exemplars=[{"box": [1, 1, 4, 4], "frame_id": 3}])
    keys = {detection_cache_key(f, "apple", "sam3", "v", d.config(), None) for d in (a, b, neg)}
    assert len(keys) == 3
    assert "negative_exemplars" not in a.config()
    with pytest.raises(ValueError):
        sam3.Sam3Detector(dtype="int8")
    with pytest.raises(ValueError):
        sam3.Sam3Detector(negative_exemplars=[{"box": [5, 5, 1, 1], "frame_id": 0}])
    with pytest.raises(ValueError):
        sam3.Sam3Detector(negative_exemplars=[{"box": [1, 1, 5, 5]}])


def test_postprocess_matches_transformers_and_chunks() -> None:
    """Chunked post-processing equals the stock ``post_process_instance_segmentation``."""
    tr = pytest.importorskip("transformers")
    g = torch.Generator().manual_seed(0)
    out = SimpleNamespace(
        pred_logits=torch.randn(1, 12, generator=g) * 3,
        pred_boxes=torch.rand(1, 12, 4, generator=g).sort(dim=-1).values,
        pred_masks=torch.randn(1, 12, 9, 7, generator=g) * 4,
        presence_logits=torch.tensor([[1.5]]),
    )
    ref = tr.Sam3ImageProcessor().post_process_instance_segmentation(
        out, threshold=0.2, mask_threshold=0.5, target_sizes=[(31, 45)]
    )[0]
    for chunk in (1, 4, 50):
        s, b, m = sam3.postprocess(out, 31, 45, 0.2, 0.5, True, chunk)
        assert m is not None and m.shape == (len(s), 31, 45)
        np.testing.assert_allclose(s, ref["scores"].numpy(), rtol=1e-6)
        np.testing.assert_allclose(b, ref["boxes"].numpy(), rtol=1e-5)
        np.testing.assert_array_equal(m, ref["masks"].numpy().astype(bool))
    assert sam3.postprocess(out, 31, 45, 0.2, 0.5, False)[2] is None
    with pytest.raises(ValueError):
        sam3.Sam3Detector(mask_chunk=0)
