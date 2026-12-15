"""Q6 mask-based lifting: SAM 3 box masks on a downscaled grid, scale-aware mask lifting and the
v4 mask-centroid triangulation point (docs/REPORT.md "Pre-registration: Q6 mask-based lifting")."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from countonce.config import Config
from countonce.detect.masks import (
    MaskCache,
    Sam3TrackerMaskProducer,
    attach_masks,
    box_to_mask,
    build_mask_producer,
    mask_cache_key,
    mask_grid_shape,
)
from countonce.lift import lift_detections, mask_centroid, mask_scale
from countonce.merge.triangulate import V4Associator, V4Config
from countonce.pipeline import _make_associator
from countonce.types import Detection, Frame, LiftedDetection
from tests.test_lift_cluster import _plane_recon
from tests.test_triangulate_v4 import lifted_scene, make_recon, objects


def test_mask_grid_shape():
    assert mask_grid_shape(4000, 6000, 1024) == (683, 1024)
    assert mask_grid_shape(1024, 1024, 1024) == (1024, 1024)
    assert mask_grid_shape(60, 80, None) == (60, 80)
    assert mask_grid_shape(60, 80, 2048) == (60, 80)


class _Inputs(dict):
    def to(self, device):
        return self


class _FakeSam3Processor:
    """Mimics Sam3TrackerProcessor: boxes pass through; masks are resized to the asked size."""

    def __init__(self):
        self.sizes = []

    def __call__(self, images, input_boxes, return_tensors):
        import torch

        return _Inputs(
            {"pixel_values": torch.zeros(1, 3, 8, 8), "input_boxes": torch.tensor(input_boxes)}
        )

    def post_process_masks(self, masks, sizes, binarize=True):
        import torch

        self.sizes.append(tuple(sizes[0]))
        h, w = sizes[0]
        n = masks.shape[1]
        return [torch.ones(n, 3, h, w, dtype=torch.bool)]  # spills outside every box


class _FakeSam3Model:
    def __init__(self):
        self.embed_calls = 0
        self.chunks = []

    def get_image_embeddings(self, pixel_values):
        self.embed_calls += 1
        return ["emb"]

    def __call__(self, image_embeddings, input_boxes, multimask_output):
        import torch

        assert image_embeddings == ["emb"] and multimask_output is True
        n = input_boxes.shape[1]
        self.chunks.append(n)
        return type(
            "O",
            (),
            {
                "pred_masks": torch.zeros(1, n, 3, 4, 4),
                "iou_scores": torch.tensor([[[0.1, 0.9, 0.2]] * n]),
            },
        )()


def test_sam3_producer_encodes_once_chunks_boxes_and_downscales():
    pytest.importorskip("torch")
    h, w = 400, 600
    boxes = [(0, 0, 100, 50), (300, 200, 600, 400), (10, 10, 20, 20)]
    proc, model = _FakeSam3Processor(), _FakeSam3Model()
    prod = Sam3TrackerMaskProducer(
        revision="r1", device="cpu", max_side=300, chunk=2, model=model, processor=proc
    )
    ms = prod.masks(np.zeros((h, w, 3), np.uint8), boxes)
    assert model.embed_calls == 1 and model.chunks == [2, 1]
    assert proc.sizes == [(200, 300), (200, 300)]  # straight to the storage grid
    for m, b in zip(ms, boxes, strict=True):
        assert m.dtype == bool and m.shape == (200, 300)
        assert np.array_equal(m, box_to_mask([v / 2 for v in b], 200, 300))  # clipped to its box
    assert prod.version == "hf:facebook/sam3@r1:max300"
    assert prod.masks(np.zeros((h, w, 3), np.uint8), []) == []
    other = Sam3TrackerMaskProducer(revision="r1", max_side=1024, model=model, processor=proc)
    f = Frame(id=0, path=Path("x"), width=w, height=h, sha256="s")
    assert mask_cache_key(f, "d", prod, boxes) != mask_cache_key(f, "d", other, boxes)
    with pytest.raises(ValueError):
        Sam3TrackerMaskProducer(chunk=0)


def test_build_sam3_producer_uses_max_side():
    p = build_mask_producer("sam3", max_side=512)
    assert isinstance(p, Sam3TrackerMaskProducer) and p.max_side == 512
    assert Config(masks="sam3").mask_max_side == 512
    assert Config().v4_centre == "box"


def test_attach_masks_caches_downscaled_masks(tmp_path):
    p = tmp_path / "f.png"
    Image.fromarray(np.zeros((60, 80, 3), np.uint8)).save(p)
    frame = Frame(id=0, path=p, width=80, height=60, sha256="sha")
    det = Detection(id="0:0", frame_id=0, score=0.9, box_xyxy=np.array([10.0, 10, 30, 30]))

    class Half:
        name, version = "half", "1"

        def masks(self, image, boxes):
            return [box_to_mask([v / 2 for v in b], 30, 40) for b in boxes]

    cache = MaskCache(tmp_path / "m")
    (a,) = attach_masks([det], [frame], Half(), "d@1", cache)
    (b,) = attach_masks([det], [frame], Half(), "d@1", cache)  # served from the cache
    assert a.mask.shape == b.mask.shape == (30, 40)
    assert np.array_equal(a.mask, b.mask)


def test_lift_downscaled_mask_matches_full_mask():
    recon = _plane_recon()  # 60 x 80 grid, frame of the same size
    frame = Frame(id=0, path=Path("x"), width=160, height=120, sha256="s")  # 2x the recon grid
    full = np.zeros((120, 160), bool)
    full[20:60, 40:120] = True
    half = full[::2, ::2]
    d_full = Detection(id="0:0", frame_id=0, score=0.9, mask=full)
    d_half = Detection(id="0:1", frame_id=0, score=0.9, mask=half)
    a, b = lift_detections([d_full, d_half], recon, frames={0: frame})
    assert a.ok and b.ok
    np.testing.assert_allclose(a.xyz, b.xyz)
    assert a.size == pytest.approx(b.size)
    assert mask_scale(d_half, frame) == (2.0, 2.0) and mask_scale(d_full, frame) == (1.0, 1.0)
    np.testing.assert_allclose(mask_centroid(d_half, frame), mask_centroid(d_full, frame))
    np.testing.assert_allclose(mask_centroid(d_full, frame), [80.0, 40.0])
    empty = Detection(id="0:2", frame_id=0, score=0.9, box_xyxy=np.array([0.0, 0, 4, 4]))
    assert mask_centroid(empty, frame) is None


def _shifted(lifted, shift_px, seed=0, with_masks=True):
    """Boxes moved off the true projection; masks (when kept) centred on it."""
    rng = np.random.default_rng(seed)
    out = []
    for ld in lifted:
        box = ld.det.box_xyxy
        c = (box[:2] + box[2:]) / 2
        mask = None
        if with_masks:
            mask = np.zeros((240, 320), bool)
            cx, cy = int(round(c[0])), int(round(c[1]))
            mask[cy - 2 : cy + 2, cx - 2 : cx + 2] = True  # centroid = (cx, cy)
        off = rng.choice([-1.0, 1.0], 2) * shift_px
        det = Detection(
            id=ld.det.id, frame_id=ld.det.frame_id, score=0.9, box_xyxy=box + np.r_[off, off],
            mask=mask,
        )  # fmt: skip
        out.append(LiftedDetection(det=det, xyz=ld.xyz, size=ld.size, lift_conf=0.9))
    return out


def test_v4_mask_centre_uses_the_mask_and_box_mode_ignores_it():
    recon = make_recon(6)
    pts = objects(8, seed=7)
    clean, truth = lifted_scene(recon, pts, 0.25)
    n_true = len(set(truth.values()))
    masked = _shifted(clean, 6.0)
    bare = _shifted(clean, 6.0, with_masks=False)

    def run(lifted, centre):
        a = V4Associator(V4Config(use_appearance=False, centre=centre))
        return len(a.associate(lifted, recon).instances), a.last_centre

    n_mask, used = run(masked, "mask")
    assert n_mask == n_true and used == {"mask": len(masked), "box": 0}
    n_box, _ = run(masked, "box")
    assert n_box > n_true  # box centres are off by the shift; v4 splits objects
    assert run(bare, "box")[0] == n_box  # masks are ignored in box mode, bit for bit
    n_fallback, used = run(bare, "mask")
    assert n_fallback == n_box and used == {"mask": 0, "box": len(bare)}


def test_config_wires_v4_centre():
    a = _make_associator(Config(assoc="v4", appearance=False, v4_centre="mask"), 0.5)
    assert a.config.centre == "mask"
    assert _make_associator(Config(assoc="v4", appearance=False), 0.5).config.centre == "box"
