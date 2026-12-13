"""CountGD is planned (fails loudly); CountGD++ builds lazily; gdino is the default."""

import pytest

from countonce.config import Config
from countonce.errors import PlannedComponentError
from countonce.pipeline import build_detector
from countonce.routing import LiveRoute


def test_default_detector_is_gdino():
    assert Config().detector == "gdino"
    assert LiveRoute().detector == "gdino"


def test_planned_countgd_raises_clear_error():
    with pytest.raises(PlannedComponentError, match="planned"):
        build_detector(Config(detector="countgd"))


def test_countgdpp_builds_without_downloading_anything():
    det = build_detector(Config(detector="countgdpp", cache_dir=None))
    assert det.name == "countgdpp" and det._model is None


def test_default_builds_hf_gdino_lazily():
    det = build_detector(Config())
    assert det.name == "groundingdino"
    assert det.backend == "hf"
