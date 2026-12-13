"""Pre-registered v6 / SOTA ablations: protocol parity with v5 and guard rails (CPU only)."""

import re
from pathlib import Path

import pytest
import yaml

from countonce.config import Config

ROOT = Path(__file__).resolve().parents[1]
V5 = yaml.safe_load((ROOT / "configs/pivot_a_v5.yaml").read_text())
ARMS = {
    "full": (True, "noise", "msac"),
    "refine": (True, "fixed", "none"),
    "noisegate": (False, "noise", "none"),
    "msac": (False, "fixed", "msac"),
}


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_v6_arm_matches_the_v5_protocol_and_changes_only_its_switches(arm):
    text = (ROOT / f"configs/ablate_v6_{arm}.yaml").read_text()
    spec = yaml.safe_load(text)
    assert "PRE-REGISTERED" in text and "P1" in text and "P2" in text and "P3" in text
    for key in ("views", "random_samples", "even_sample", "seed", "grid"):
        assert spec[key] == V5[key], key
    assert spec["folds"] == {} and spec["protocol"] == "v4_loso"
    fx = spec["fixed"]
    assert fx["assoc"] == "v6" and "v4_trim_frac" not in fx
    assert (fx["v6_refine_poses"], fx["v6_gate_mode"], fx["v6_robust"]) == ARMS[arm]
    shared = {k: v for k, v in V5["fixed"].items() if k != "v4_trim_frac" and k != "assoc"}
    assert {k: fx[k] for k in shared} == shared
    for cell in spec["grid"]:
        cfg = Config(**fx, **{k: v for k, v in cell.items() if k != "name"})
        assert cfg.assoc == "v6"


def test_ablate_sota_refuses_the_test_split_and_covers_every_domain():
    from bench import ablate_sota
    from synth.sparsecount import PROMPTS

    with pytest.raises(SystemExit, match="val split only"):
        ablate_sota._val_only("test")
    assert ablate_sota._val_only("val") == "val"
    assert set(ablate_sota.DISTRACTORS) == set(PROMPTS)


def test_queue_runs_only_registered_configs_and_waits_for_pre_lock_jobs():
    q = (ROOT / "scripts/queue_gpu_ablations.sh").read_text()
    for arm in re.findall(r"v6_arm (\w+)", q) + ["refine", "msac", "noisegate"]:
        assert (ROOT / f"configs/ablate_v6_{arm}.yaml").exists()
    assert "tmux has-session -t v5run" in q and "tmux has-session -t g7run" in q
    assert "countonce.gpu_lock run --wait" in q and "pgrep" not in q
    assert q.index("v6_arm full") < q.index("for arm in refine")  # primary first


def test_sota_env_never_installs_into_the_main_venv():
    s = (ROOT / "scripts/setup_sota_env.sh").read_text()
    assert ".venv/bin/pip" not in s and "uv run" not in s and "uv sync" not in s
    assert "--constraint" in s and "countonce_base_venv.pth" in s
    ignored = (ROOT / ".gitignore").read_text()
    assert ".venv-sota/" in ignored and "third_party/" in ignored


def test_own_capture_methods_are_frozen_and_predict_uses_k10(tmp_path, monkeypatch):
    from bench import own_capture

    names = [m["name"] for m in own_capture.methods()]
    assert names == ["sum", "max", "median", "tracking", "countonce_v4"]
    v4 = own_capture.methods()[-1]["config"]
    assert v4["assoc"] == "v4" and v4["static_check"] == "warn"
    monkeypatch.setattr(own_capture, "OUT", tmp_path)
    head = "scene_id,method,n_views,pred,status\n"
    rows = ["a,max,10,4,ok", "a,max,10,6,ok", "a,max,20,9,ok", "b,max,5,3,ok", "b,max,3,1,error"]
    (tmp_path / "runs.csv").write_text(head + "\n".join(rows) + "\n")
    assert own_capture.predict() == 0
    got = (tmp_path / "predictions.csv").read_text().splitlines()
    assert got == ["scene_id,method,pred,k", "a,max,5.0,10", "b,max,3.0,5"]


def test_queue_never_lets_select_rewrite_a_committed_config():
    q = (ROOT / "scripts/queue_gpu_ablations.sh").read_text()
    body = q[q.index("v6_arm() {") : q.index("\n}\n", q.index("v6_arm() {"))]
    assert 'cp "configs/ablate_v6_$arm.yaml" "$cfg"' in body
    assert "--config configs/" not in body and "cfg=results/ablate_v6_" in body


def test_sota_smoke_finds_real_fruitnerf_images():
    tree = ROOT / "data/fruitnerf/FruitNeRF_Dataset/tree_01/images"
    if not tree.is_dir():
        pytest.skip("FruitNeRF data not present")
    src = (ROOT / "bench/ablate_sota.py").read_text()
    assert "FruitNeRF_Dataset/tree_01/images" in src and "suffix.lower()" in src
    imgs = [p for p in tree.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    assert len(imgs) >= 3
