"""A3 exemplar path: prompt-only, exemplar-only and both, with stub detectors (no GPU)."""

from __future__ import annotations

import numpy as np
import pytest
from test_pipeline import OBJECTS, PlaneRecon, make_scene

from countonce.cli import main
from countonce.config import Config, ExemplarSpec
from countonce.detect.base import Exemplar, FakeDetector, filter_by_exemplar_size
from countonce.pipeline import build_detector, build_exemplar_detector, run
from countonce.types import Detection


class SpyDetector(FakeDetector):
    """FakeDetector that records the prompt and exemplars it was called with."""

    def __init__(self, script):
        super().__init__(script)
        self.seen: list[tuple[str, list[Exemplar]]] = []

    def detect(self, frames, prompt, exemplars=None):
        self.seen.append((prompt, list(exemplars or [])))
        return super().detect(frames, prompt, exemplars)


def _cfg(tmp_path, **kw):
    return Config(out_dir=tmp_path / "out", max_frames=0, **kw)


EX = {"photo_index": 0, "box": (10.0, 10.0, 16.0, 16.0)}  # a 6x6 box, like the scripted ones


def test_prompt_only_passes_no_exemplar(tmp_path):
    img_dir, script = make_scene(tmp_path)
    det = SpyDetector(script)
    res = run(img_dir, "widgets", _cfg(tmp_path), detector=det, reconstructor=PlaneRecon())
    assert res.count == len(OBJECTS)
    assert det.seen == [("widgets", [])]


def test_exemplar_only_sends_empty_prompt_and_the_exemplar(tmp_path):
    img_dir, script = make_scene(tmp_path)
    det = SpyDetector(script)
    cfg = _cfg(tmp_path, exemplar=EX)
    res = run(img_dir, "", cfg, detector=det, reconstructor=PlaneRecon())
    assert res.count == len(OBJECTS)
    prompt, exemplars = det.seen[0]
    assert prompt == ""
    (e,) = exemplars
    assert e.box_xyxy == (10.0, 10.0, 16.0, 16.0) and e.path is not None and e.path.name == "f0.png"


def test_both_modes_send_prompt_and_exemplar(tmp_path):
    img_dir, script = make_scene(tmp_path)
    det = SpyDetector(script)
    cfg = _cfg(tmp_path, exemplar=EX)
    res = run(img_dir, "widgets", cfg, detector=det, reconstructor=PlaneRecon())
    assert res.count == len(OBJECTS)
    prompt, exemplars = det.seen[0]
    assert prompt == "widgets" and len(exemplars) == 1


def test_size_filter_drops_boxes_outside_the_band(tmp_path):
    img_dir, script = make_scene(tmp_path)
    script = {k: [*v, (0.0, 0.0, 40.0, 40.0, 0.95)] for k, v in script.items()}  # one huge box
    res = run(
        img_dir, "", _cfg(tmp_path, exemplar=EX), detector=SpyDetector(script),
        reconstructor=PlaneRecon(),
    )  # fmt: skip
    assert res.count == len(OBJECTS)  # huge boxes (6.7x the exemplar) filtered out
    cfg_off = _cfg(tmp_path, exemplar=EX, exemplar_size_band=None)
    unfiltered = run(img_dir, "", cfg_off, detector=SpyDetector(script), reconstructor=PlaneRecon())
    assert unfiltered.count != len(OBJECTS)  # the band is what removed them


def test_neither_prompt_nor_exemplar_is_a_clear_error(tmp_path):
    img_dir, script = make_scene(tmp_path)
    with pytest.raises(ValueError, match="text prompt, an exemplar"):
        run(
            img_dir, "  ", _cfg(tmp_path), detector=FakeDetector(script), reconstructor=PlaneRecon()
        )


def test_exemplar_photo_out_of_range_and_box_outside_photo(tmp_path):
    img_dir, script = make_scene(tmp_path)
    kw = {"detector": FakeDetector(script), "reconstructor": PlaneRecon()}
    with pytest.raises(ValueError, match="out of range"):
        run(img_dir, "", _cfg(tmp_path, exemplar={"photo_index": 9, "box": EX["box"]}), **kw)
    with pytest.raises(ValueError, match="outside photo"):
        run(img_dir, "", _cfg(tmp_path, exemplar={"photo_index": 0, "box": (0, 0, 500, 500)}), **kw)


def test_exemplar_only_routes_to_owlv2_and_refuses_tiling():
    from countonce.detect.owlv2 import Owlv2Detector

    det = build_exemplar_detector(Config(exemplar=EX))
    assert isinstance(det, Owlv2Detector) and det.supports_exemplars
    with pytest.raises(ValueError, match="tiling"):
        build_exemplar_detector(Config(exemplar=EX, tile_size=640))
    assert build_detector(Config(exemplar=EX)).name != "owlv2"  # both: configured detector


def test_exemplar_spec_validation():
    with pytest.raises(ValueError):
        ExemplarSpec(photo_index=0, box=(5, 5, 4, 9))
    with pytest.raises(ValueError):
        Config(exemplar_size_band=(2.0, 0.5))


def test_filter_by_exemplar_size_unit():
    def d(w):
        return Detection("x", 0, 0.9, np.array([0.0, 0.0, w, w]))

    kept = filter_by_exemplar_size([d(2), d(6), d(20)], (0, 0, 6, 6), (0.5, 2.0))
    assert [x.box_xyxy[2] for x in kept] == [6.0]  # 2 is 0.33x, 20 is 3.3x


def test_cli_exemplar_errors(tmp_path, capsys):
    img_dir, _ = make_scene(tmp_path)
    rc = main(["run", str(img_dir), "--out", str(tmp_path / "o")])
    assert rc == 2 and "text prompt, an exemplar" in capsys.readouterr().err
    argv = ["run", str(img_dir), "--exemplar-photo", "9", "--exemplar-box", "1", "1", "5", "5"]
    rc = main([*argv, "--out", str(tmp_path / "o")])
    assert rc == 2 and "out of range" in capsys.readouterr().err
