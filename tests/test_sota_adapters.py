"""CountGD++ and MapAnything adapters on CPU with fake backends (no weights, no GPU)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from countonce.config import Config
from countonce.detect.base import Exemplar
from countonce.detect.countgdpp import CountGDPPDetector, cxcywh_to_xyxy
from countonce.detect.prompts import detect_with_negatives, parse_prompt
from countonce.pipeline import build_detector, build_reconstructor
from countonce.recon.adapter import MethodReconstructor, to_dense_recon
from countonce.recon.mapanything import (
    APACHE_CHECKPOINT,
    NC_CHECKPOINT,
    MapAnythingMethod,
    cam2world_to_extrinsics,
    preds_to_recon,
)
from countonce.types import Frame


def _png(path: Path, w: int = 64, h: int = 48) -> Path:
    rng = np.random.default_rng(len(str(path)))
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(path)
    return path


def _frames(tmp_path, n=2, w=64, h=48):
    return [
        Frame(id=i, path=_png(tmp_path / f"f{i}.png", w, h), width=w, height=h, sha256=f"s{i}")
        for i in range(n)
    ]


# ------------------------------------------------------------------------- CountGD++
class FakeCount:
    def __init__(self):
        self.calls = []

    def __call__(self, model, image, text, **kw):
        self.calls.append({"image_size": image.size, "text": text, **kw})
        return {
            "count": 3,
            "boxes": np.array([[0.5, 0.5, 0.25, 0.5], [0.1, 0.1, 0.4, 0.4], [0.9, 0.9, 0.1, 0.1]]),
            "scores": np.array([0.4, 0.9, 0.01]),
        }


def test_cxcywh_to_xyxy_scales_and_clips():
    out = cxcywh_to_xyxy(np.array([[0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.4, 0.4]]), 100, 50)
    assert out.tolist() == [[25.0, 12.5, 75.0, 37.5], [0.0, 0.0, 20.0, 10.0]]


def test_countgdpp_passes_positive_and_negative_text_and_exemplars(tmp_path):
    frames = _frames(tmp_path)
    neg_img = _png(tmp_path / "leaf.png")
    fake = FakeCount()
    det = CountGDPPDetector(
        floor=0.05,
        negative_texts=["stem"],
        negative_exemplars=[{"path": neg_img, "box": [1, 2, 10, 12]}],
        model=object(),
        count_fn=fake,
    )
    ex = [Exemplar(frame_id=0, box_xyxy=(4.0, 4.0, 20.0, 20.0), path=frames[0].path)]
    dets = det.detect(frames, "apples, not leaves", ex)
    call = fake.calls[0]
    assert call["text"] == "apples"
    assert call["negative_texts"] == ["leaves", "stem", ""]
    assert call["negative_exemplar_boxes"] == [None, None, [[1.0, 2.0, 10.0, 12.0]]]
    assert call["negative_exemplar_images"][:2] == [None, None]
    assert call["exemplar_boxes"] == [[4.0, 4.0, 20.0, 20.0]] and call["conf_thresh"] == 0.05
    assert len(fake.calls) == 2  # one call per frame
    # sorted by score, the 0.01 box dropped by the floor, pixels in the frame's own size
    f0 = [d for d in dets if d.frame_id == 0]
    assert [d.id for d in f0] == ["0:0", "0:1"] and [d.score for d in f0] == [0.9, 0.4]
    assert np.allclose(f0[0].box_xyxy, [0.0, 0.0, 19.2, 14.4]) and f0[0].label == "apples"


def test_countgdpp_text_only_negatives_send_no_visual_lists(tmp_path):
    fake = FakeCount()
    det = CountGDPPDetector(model=object(), count_fn=fake)
    det.detect(_frames(tmp_path, 1), "red apples")
    call = fake.calls[0]
    assert call["negative_texts"] is None and call["negative_exemplar_boxes"] is None


def test_countgdpp_config_is_a_cache_key_and_inputs_are_validated(tmp_path):
    img = _png(tmp_path / "n.png")
    a = CountGDPPDetector(negative_texts=["leaf"]).config()
    b = CountGDPPDetector(
        negative_texts=["leaf"], negative_exemplars=[{"path": img, "box": [0, 0, 5, 5]}]
    ).config()
    assert a != b and a == CountGDPPDetector(negative_texts=[" leaf "]).config()
    with pytest.raises(ValueError, match="xyxy"):
        CountGDPPDetector(negative_exemplars=[{"path": img, "box": [5, 0, 1, 5]}])
    with pytest.raises(ValueError, match="text prompt or an exemplar"):
        CountGDPPDetector(model=object(), count_fn=FakeCount()).detect(_frames(tmp_path, 1), "")


def test_pipeline_routes_negatives_natively_through_wrappers(tmp_path):
    fake = FakeCount()
    det = CountGDPPDetector(model=object(), count_fn=fake)

    class Wrapper:  # stands in for CachedDetector / TiledDetector (they expose `inner`)
        name, version, inner = det.name, det.version, det

        def detect(self, frames, prompt, exemplars=None):
            return det.detect(frames, prompt, exemplars)

    out = detect_with_negatives(
        Wrapper(), _frames(tmp_path, 1), parse_prompt("apples, not leaves"), 0.0
    )
    assert len(fake.calls) == 1  # one native call, no second negative caption
    assert fake.calls[0]["negative_texts"] == ["leaves"] and len(out) == 2
    built = build_detector(Config(detector="countgdpp", detector_options={"floor": 0.1}))
    assert isinstance(built, CountGDPPDetector) and built.floor == 0.1


# ------------------------------------------------------------------------- MapAnything
def _pose(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    c2w = np.eye(4)
    c2w[:3, :3], c2w[:3, 3] = q, rng.normal(size=3)
    return c2w


def test_cam2world_inverse_maps_world_points_into_the_camera():
    rng = np.random.default_rng(0)
    c2w = np.stack([_pose(rng) for _ in range(3)])
    ext = cam2world_to_extrinsics(c2w)
    x_cam = np.array([0.1, -0.2, 2.0])
    for v in range(3):
        x_world = c2w[v, :3, :3] @ x_cam + c2w[v, :3, 3]
        assert np.allclose(ext[v, :, :3] @ x_world + ext[v, :, 3], x_cam)


def _fake_preds(n, h, w, rng):
    out = []
    for i in range(n):
        depth = np.full((1, h, w, 1), 2.0 + i)
        mask = np.ones((1, h, w, 1))
        mask[0, 0, :, 0] = 0  # first row invalid
        out.append(
            {
                "camera_poses": _pose(rng)[None],
                "intrinsics": np.array([[[50.0, 0, w / 2], [0, 50.0, h / 2], [0, 0, 1]]]),
                "depth_z": depth,
                "conf": rng.uniform(1, 5, (1, h, w)),
                "pts3d": rng.normal(size=(1, h, w, 3)),
                "mask": mask,
                "metric_scaling_factor": np.array([1.7]),
            }
        )
    return out


def test_preds_to_recon_masks_invalid_pixels_and_records_metric_scale(tmp_path):
    rng = np.random.default_rng(1)
    preds = _fake_preds(2, 14, 28, rng)
    rec = preds_to_recon(preds, [tmp_path / "a.png", tmp_path / "b.png"], conf_percentile=0)
    assert rec.extrinsics.shape == (2, 3, 4) and rec.intrinsics.shape == (2, 3, 3)
    assert rec.depth.shape == (2, 14, 28) and rec.image_hw == (14, 28)
    assert (rec.depth[:, 0] == 0).all() and (rec.depth_conf[:, 0] == 0).all()
    assert len(rec.points) == 2 * 13 * 28  # masked row dropped
    assert rec.extra["metric_scale"] is True and rec.extra["metric_scaling_factor"] == [1.7, 1.7]
    with pytest.raises(ValueError):
        preds_to_recon(preds, [tmp_path / "a.png"])


class FakeModel:
    def __init__(self):
        self.kwargs = None
        self.views = None

    def infer(self, views, **kw):
        self.views, self.kwargs = views, kw
        h, w = views[0]["img"].shape[-2:]
        return _fake_preds(len(views), int(h), int(w), np.random.default_rng(2))


def test_mapanything_method_builds_views_on_the_crop_grid_and_reaches_dense_recon(tmp_path):
    frames = _frames(tmp_path, 3, w=64, h=48)
    model = FakeModel()
    method = MapAnythingMethod(device="cpu", model=model, minibatch_size=2)
    rec = MethodReconstructor(method, "mapanything")
    assert rec.preprocess_mode == "crop"
    dense = rec.reconstruct(frames)
    v0 = model.views[0]
    assert tuple(v0["img"].shape) == (1, 3, 392, 518)  # 4:3 -> 518 wide, 14-px patch grid
    assert v0["data_norm_type"] == ["dinov2"] and v0["true_shape"].tolist() == [[392, 518]]
    assert abs(float(v0["img"].mean())) < 3  # normalised, not 0..255
    assert model.kwargs["memory_efficient_inference"] is True
    assert model.kwargs["minibatch_size"] == 2 and model.kwargs["apply_mask"] is True
    assert dense.n_views == 3 and dense.depth.shape == (3, 392, 518)
    assert np.isfinite(dense.world_points).all()


def test_mapanything_licence_config_and_pipeline_wiring():
    assert MapAnythingMethod(model=object()).licence == "Apache-2.0"
    assert MapAnythingMethod(checkpoint=NC_CHECKPOINT, model=object()).licence == "CC-BY-NC-4.0"
    assert MapAnythingMethod(model=object()).config()["checkpoint"] == APACHE_CHECKPOINT
    with pytest.raises(ValueError):
        MapAnythingMethod(checkpoint="someone/else")
    rec = build_reconstructor(Config(backbone="mapanything", backbone_options={"device": "cpu"}))
    assert rec.name == "mapanything" and rec.method.model is None  # nothing loaded yet
    assert to_dense_recon  # imported adapter path is the one VGGT uses
