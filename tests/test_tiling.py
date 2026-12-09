import numpy as np
import pytest
from PIL import Image

from countonce.detect.base import FakeDetector
from countonce.detect.tiling import TiledDetector, tile_origins, tile_windows, wbf_merge
from countonce.types import Detection, Frame


class WindowDetector:
    """Fake model: clipped intersection of ground-truth boxes with each tile.

    ``wins[tile.id]`` gives the tile's origin (tile index == window index).
    """

    name = "win"
    version = "0"

    def __init__(self, gt, wins, score=0.9):
        self.gt, self.wins, self.score = gt, wins, score

    def config(self):
        return {}

    def detect(self, frames, prompt, exemplars=None):
        out = []
        for f in frames:
            x0, y0 = self.wins[f.id][:2]
            for a, b, c, d in self.gt:
                ix0, iy0 = max(a, x0), max(b, y0)
                ix1, iy1 = min(c, x0 + f.width), min(d, y0 + f.height)
                if ix1 - ix0 > 1 and iy1 - iy0 > 1:
                    out.append(
                        Detection(
                            Detection.make_id(f.id, len(out)), f.id, self.score,
                            np.array([ix0 - x0, iy0 - y0, ix1 - x0, iy1 - y0], float),
                        )
                    )  # fmt: skip
        return out


def _frame(tmp_path, w, h, fid=0):
    p = tmp_path / f"f{fid}.png"
    Image.new("RGB", (w, h), (10, 20, 30)).save(p)
    return Frame(fid, p, w, h, f"sha{fid}")


def test_tile_origins_cover_and_end_flush():
    assert tile_origins(100, 200, 0.2) == [0]
    xs = tile_origins(1000, 400, 0.25)
    assert xs[0] == 0 and xs[-1] == 600 and all(b > a for a, b in zip(xs, xs[1:], strict=False))


@pytest.mark.parametrize("overlap", [0.0, 0.2])
def test_box_split_across_seam_returns_one_box(tmp_path, overlap):
    w = h = 1000
    f = _frame(tmp_path, w, h)
    wins = tile_windows(w, h, 500, overlap)
    gt = [(470.0, 300.0, 540.0, 360.0)]  # straddles the x=500 seam
    td = TiledDetector(
        WindowDetector(gt, wins), tile_size=500, tile_overlap=overlap, include_full=False
    )
    out = td.detect([f], "apple")
    assert len(out) == 1
    assert np.allclose(out[0].box_xyxy, gt[0], atol=1.0)
    assert out[0].frame_id == 0


@pytest.mark.parametrize("merge", ["nms", "wbf"])
def test_seam_box_with_full_pass(tmp_path, merge):
    w = h = 1000
    f = _frame(tmp_path, w, h)
    wins = [(0, 0, w, h), *tile_windows(w, h, 500, 0.0)]
    gt = [(470.0, 300.0, 540.0, 360.0), (100.0, 100.0, 150.0, 150.0)]
    td = TiledDetector(WindowDetector(gt, wins), tile_size=500, tile_overlap=0.0, merge=merge)
    assert len(td.detect([f], "apple")) == 2


def test_tile_size_at_least_image_size_matches_untiled(tmp_path):
    f = _frame(tmp_path, 800, 600)
    script = {0: [(10.0, 10.0, 50.0, 50.0, 0.9), (60.0, 60.0, 90.0, 90.0, 0.4)]}
    plain = FakeDetector(script).detect([f], "apple")
    for size in (800, 1024, 0):
        tiled = TiledDetector(FakeDetector(script), tile_size=size).detect([f], "apple")
        assert [d.id for d in tiled] == [d.id for d in plain]
        assert [d.score for d in tiled] == [d.score for d in plain]
        for a, b in zip(tiled, plain, strict=True):
            assert np.array_equal(a.box_xyxy, b.box_xyxy)


def test_config_includes_tiling_for_cache_key():
    a = TiledDetector(FakeDetector(), tile_size=640).config()
    b = TiledDetector(FakeDetector(), tile_size=960).config()
    assert a != b and "tiling" in a


def test_wbf_fuses_overlapping_boxes():
    boxes = [np.array([0, 0, 10, 10.0]), np.array([1, 1, 11, 11.0]), np.array([50, 50, 60, 60.0])]
    fb, fs = wbf_merge(boxes, [0.8, 0.6, 0.5], 0.5)
    assert len(fb) == 2 and fs[0] == pytest.approx(0.7)


def test_config_tile_size_wraps_detector():
    from countonce.config import Config
    from countonce.pipeline import build_detector

    assert not isinstance(build_detector(Config(detector="color_blob")), TiledDetector)
    tiled = build_detector(
        Config(detector="color_blob", tile_size=640, tile_overlap=0.3, tile_merge="wbf")
    )
    assert isinstance(tiled, TiledDetector)
    assert (tiled.tile_size, tiled.tile_overlap, tiled.merge) == (640, 0.3, "wbf")
    assert tiled.config()["tiling"]["tile_size"] == 640
