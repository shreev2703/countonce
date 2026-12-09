"""FruitNeRF loader on a tiny fixture that mirrors the verified Zenodo layout."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from bench.datasets import fruitnerf as F
from bench.datasets import load_dataset
from bench.datasets import validate as V


def _img(path: Path, seed: int, ext: str = "JPEG") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.default_rng(seed).integers(0, 255, (24, 32, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, format=ext)


def _scene(d: Path, n: int, ext: str, seed: int) -> None:
    suffix = ".JPG" if ext == "JPEG" else ".png"
    for i in range(n):
        _img(d / "images" / f"frame_{i:05d}{suffix}", seed * 100 + i, ext)
    mats = [np.eye(4).tolist() for _ in range(n)]
    (d / "transforms.json").write_text(
        json.dumps({"frames": [{"transform_matrix": m} for m in mats]})
    )


def _fixture(root: Path) -> Path:
    real = root / "FruitNeRF_Dataset"
    for i in (1, 2, 3):
        _scene(real / f"tree_{i:02d}", 3, "JPEG", i)
    (real / "Readme.md").write_text(
        "# x\n## FruitCount\n\n**Tree 01:**  179\n\n**Tree 02:**  113\n\n**Tree 03:**  291\n"
    )
    syn = root / "FruitNeRF_Synthetic"
    for k, (fruit, n_obj) in enumerate([("apple", 4), ("plum", 2)], start=1):
        for sam in ("", "_SAM"):
            d = syn / f"{k:02d}_{fruit}_tree_1024x1024_#300{sam}"
            _scene(d, 2, "PNG", 10 + k)
            (d / "fruits.obj").write_text(
                "# Blender\nmtllib f.mtl\n"
                + "".join(f"o {fruit}_{j}\nv 0 0 0\nf 1 1 1\n" for j in range(n_obj))
            )
    return root


def test_loads_real_and_synthetic_with_gt(tmp_path: Path) -> None:
    scenes = F.load_fruitnerf(_fixture(tmp_path))
    got = {s.scene_id: (s.count, s.tier, s.prompt, len(s.frames)) for s in scenes}
    assert got == {
        "fruitnerf_real_tree_01": (179, "real", "apple", 3),
        "fruitnerf_real_tree_02": (113, "real", "apple", 3),
        "fruitnerf_real_tree_03": (291, "real", "apple", 3),
        "fruitnerf_synth_apple": (4, "synthetic", "apple", 2),
        "fruitnerf_synth_plum": (2, "synthetic", "plum", 2),
    }
    assert all("poses" not in s.extra for s in scenes)  # poses ignored by default
    assert [s.tier for s in scenes][:3] == ["real"] * 3  # real trees first


def test_poses_opt_in_and_registry(tmp_path: Path) -> None:
    root = _fixture(tmp_path)
    scenes = load_dataset("fruitnerf", root, with_poses=True, max_frames=2)
    assert all(len(s.extra["poses"]) >= 2 for s in scenes)
    assert all(len(s.frames) == 2 for s in scenes if s.tier == "real")


def test_sam_duplicates_and_fuji_scenes_skipped(tmp_path: Path) -> None:
    root = _fixture(tmp_path)
    _scene(root / "FruitNeRF_Dataset" / "Fuji_row_01", 2, "JPEG", 99)
    scenes, skipped = F.discover_fruitnerf(root)
    reasons = {(k.scene.split("/")[-1], k.reason) for k in skipped}
    assert ("Fuji_row_01", "fuji_sfm_derived") in reasons
    assert sum(r == "sam_duplicate" for _, r in reasons) == 2
    assert not any("fuji" in s.scene_id.lower() for s in scenes)


def test_validate_dataset_clean_and_missing_root(tmp_path: Path) -> None:
    q = V.validate_dataset("fruitnerf", _fixture(tmp_path / "d"), tmp_path / "q.jsonl")
    assert q.n_scenes == 5 and not q.quarantined
    assert F.main([str(tmp_path / "absent")]) == 2


def test_cli_prints_scene_list(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    assert F.main([str(_fixture(tmp_path))]) == 0
    out = capsys.readouterr().out
    assert "fruitnerf_real_tree_01" in out and "179" in out and "5/5 scenes clean" in out


def test_slim_extract_falls_back_to_gt_table(tmp_path: Path) -> None:
    from bench.datasets.fruitnerf import discover_fruitnerf

    for i in (1, 2, 3):
        _scene(tmp_path / "FruitNeRF_Dataset" / f"tree_{i:02d}", 2, "JPEG", i)
    for k, fruit in enumerate(["apple", "mango"], start=1):
        _scene(tmp_path / "FruitNeRF_Synthetic" / f"0{k}_{fruit}_tree_1024x1024_#300", 2, "PNG", k)
        _scene(
            tmp_path / "FruitNeRF_Synthetic" / f"0{k}_{fruit}_tree_1024x1024_#300_SAM", 2, "PNG", k
        )
    scenes, skipped = discover_fruitnerf(tmp_path)
    got = {s.scene_id: s.count for s in scenes}
    assert got == {
        "fruitnerf_real_tree_01": 179,
        "fruitnerf_real_tree_02": 113,
        "fruitnerf_real_tree_03": 291,
        "fruitnerf_synth_apple": 283,
        "fruitnerf_synth_mango": 1150,
    }
    assert sum(k.reason == "sam_duplicate" for k in skipped) == 2
