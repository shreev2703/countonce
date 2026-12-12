"""F7 driver: the v3 real-tree config mirrors the Pivot A grid and points at registry v002."""

from __future__ import annotations

import json
from pathlib import Path

from bench import match_v3_real


def test_config_matches_pivot_a_grid() -> None:
    cfg = match_v3_real.bench_config()
    assert list(cfg.views) == [3, 5, 10, 20]
    assert cfg.random_samples == 3 and cfg.even_sample and cfg.seed == 0
    (m,) = cfg.methods
    assert m.name == "co_v3_vggt"
    assert m.config["assoc"] == "v3" and m.config["backbone"] == "vggt"
    assert "threshold" not in json.dumps(m.config)  # E7-val default 0.5, never tuned here


def test_checkpoint_is_registry_v002() -> None:
    reg = json.loads(Path("models/registry.json").read_text())
    v002 = next(m for m in reg["models"] if m["version"] == "v002")
    assert Path("models", v002["path"]).as_posix() == match_v3_real.CKPT
