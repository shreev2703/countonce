"""``assoc: learned`` plug-in point (Q8): config -> associator -> v4 union-find, with fake scorers.

No matcher exists yet (``score_pairs`` raises NotImplementedError); these tests only prove the
plumbing: the config keys reach the associator, every candidate is scored in one batch, the
probabilities drive v4's union-find, and one box per photo still holds.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from test_pipeline import OBJECTS, PlaneRecon, make_scene
from test_triangulate_v4 import lifted_scene, make_recon, objects

from countonce.config import Config
from countonce.detect.base import FakeDetector
from countonce.merge.base import Associator
from countonce.merge.learned import score as learned_score
from countonce.merge.learned.associator import LearnedAssociator
from countonce.merge.learned.score import CandidatePair, require_checkpoint, score_pairs
from countonce.merge.triangulate import V4Config
from countonce.pipeline import _make_associator, run


def oracle(truth, log=None):
    """Fake scorer: 0.95 for the same ground-truth object, 0.05 otherwise."""

    def scorer(pairs):
        if log is not None:
            log.append(list(pairs))
        return np.array([0.95 if truth[p.a.det.id] == truth[p.b.det.id] else 0.05 for p in pairs])

    return scorer


def scene(n_views=5, n_obj=10, seed=1):
    recon = make_recon(n_views)
    lifted, truth = lifted_scene(recon, objects(n_obj, seed=seed), 0.25)
    return recon, lifted, truth


def test_fake_scorer_counts_exactly_and_scores_once():
    recon, lifted, truth = scene()
    calls: list[list[CandidatePair]] = []
    assoc = LearnedAssociator(oracle(truth, calls), threshold=0.5)
    assert isinstance(assoc, Associator) and assoc.name == "learned"
    res = assoc.associate(lifted, recon)
    assert len(res.instances) == len(set(truth.values()))
    for inst in res.instances:  # pure, and one box per photo
        assert len({truth[m] for m in inst.members}) == 1
        assert len({m.split(":")[0] for m in inst.members}) == len(inst.members)
    assert len(calls) == 1  # one batch per associate call
    pairs = calls[0]
    assert pairs and all(p.view_a < p.view_b for p in pairs)
    assert all(p.a.det.frame_id != p.b.det.frame_id for p in pairs)
    assert all(p.epi_dist <= V4Config().epi_thr for p in pairs)
    assert assoc.last_scored["candidates"] == len(pairs)
    merged = [e for e in res.evidence if e.merged]
    assert merged and all(e.match_prob == pytest.approx(0.95) for e in merged)


def test_scorer_rejecting_everything_leaves_one_instance_per_box():
    recon, lifted, _ = scene()
    res = LearnedAssociator(lambda ps: np.zeros(len(ps)), threshold=0.5).associate(lifted, recon)
    assert len(res.instances) == len(lifted)
    assert not any(e.merged for e in res.evidence)


def test_scorer_accepting_everything_keeps_one_box_per_photo():
    """Even p = 1 for every candidate cannot put two boxes of one photo in a track."""
    recon, lifted, _ = scene(n_views=4, n_obj=12, seed=3)
    res = LearnedAssociator(lambda ps: np.ones(len(ps)), threshold=0.5).associate(lifted, recon)
    for inst in res.instances:
        assert len({m.split(":")[0] for m in inst.members}) == len(inst.members)


def test_threshold_gates_merges():
    recon, lifted, _ = scene()
    flat = LearnedAssociator(lambda ps: np.full(len(ps), 0.6), threshold=0.7)
    assert len(flat.associate(lifted, recon).instances) == len(lifted)
    assert flat.last_scored["above_threshold"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        lambda ps: np.ones(len(ps) + 1),
        lambda ps: np.full(len(ps), 1.5),
        lambda ps: np.full(len(ps), np.nan),
    ],  # fmt: skip
)
def test_scorer_output_is_checked_against_the_contract(bad):
    recon, lifted, _ = scene(n_views=3, n_obj=4)
    with pytest.raises(ValueError, match="score_pairs"):
        LearnedAssociator(bad).associate(lifted, recon)


def test_output_does_not_depend_on_detection_order():
    recon, lifted, truth = scene(n_views=5, n_obj=8, seed=5)
    a = LearnedAssociator(oracle(truth)).associate(lifted, recon)
    b = LearnedAssociator(oracle(truth)).associate(lifted[::-1], recon)
    assert sorted(i.members for i in a.instances) == sorted(i.members for i in b.instances)


def test_stub_is_not_implemented_and_checkpoint_is_required(tmp_path):
    with pytest.raises(NotImplementedError, match="geometric matching"):
        score_pairs([], tmp_path / "m.pt")
    with pytest.raises(FileNotFoundError, match="learned_matcher.checkpoint"):
        require_checkpoint(None)
    with pytest.raises(FileNotFoundError, match="not found"):
        require_checkpoint(tmp_path / "missing.pt")


def test_geometric_matching_stays_the_default():
    cfg = Config()
    assert cfg.assoc != "learned"
    assert cfg.learned_matcher.checkpoint is None and cfg.learned_matcher.threshold == 0.5
    for name in ("v4.yaml", "detector_q3_winner.yaml"):  # shipped protocols stay geometric
        assert "learned" not in Path("configs", name).read_text()
    assert yaml.safe_load(Path("configs/v4.yaml").read_text())["fixed"]["assoc"] == "v4"


def test_yaml_keys_reach_the_associator(tmp_path, monkeypatch):
    ck = tmp_path / "matcher.pt"
    ck.write_bytes(b"")
    p = tmp_path / "c.yaml"
    p.write_text(f"assoc: learned\nlearned_matcher:\n  checkpoint: {ck}\n  threshold: 0.8\n")
    cfg = Config.from_yaml(p)
    seen = []
    recon, lifted, truth = scene()

    def fake(pairs, checkpoint):
        seen.append(checkpoint)
        return oracle(truth)(pairs)

    monkeypatch.setattr(learned_score, "score_pairs", fake)
    assoc = _make_associator(cfg, cfg.merge_k)
    assert isinstance(assoc, LearnedAssociator) and assoc.threshold == pytest.approx(0.8)
    assert len(assoc.associate(lifted, recon).instances) == len(set(truth.values()))
    assert seen == [ck]
    # larger k merges more: the threshold drops; the epipolar gate scales like v4's
    loose = _make_associator(cfg, 2 * cfg.merge_k)
    assert isinstance(loose, LearnedAssociator) and loose.threshold < 0.8
    assert loose.config.epi_thr == pytest.approx(2 * cfg.v4_epi_thr)
    with pytest.raises(ValueError):
        Config(assoc="learned", learned_matcher={"checkpoint": str(ck), "threshold": 1.5})


def test_end_to_end_pipeline_with_fake_scorer(tmp_path, monkeypatch):
    """Full ``run``: detect -> recon -> lift -> learned association -> count and result.json."""
    ck = tmp_path / "matcher.pt"
    ck.write_bytes(b"")
    img_dir, script = make_scene(tmp_path)

    def fake(pairs, checkpoint):  # same object iff the depth-lifted points coincide
        return np.array(
            [float(np.linalg.norm(np.asarray(p.a.xyz) - np.asarray(p.b.xyz)) < 0.3) for p in pairs]
        )

    monkeypatch.setattr(learned_score, "score_pairs", fake)
    cfg = Config(
        out_dir=tmp_path / "out",
        max_frames=0,
        assoc="learned",
        learned_matcher={"checkpoint": str(ck)},
        static_check="off",
    )
    res = run(img_dir, "widgets", cfg, detector=FakeDetector(script), reconstructor=PlaneRecon())
    assert sum(len(v) for v in script.values()) > len(OBJECTS)
    assert res.count == len(OBJECTS)
    assert any(e.merged for e in res.match_evidence)
    assert (tmp_path / "out" / "result.json").exists()


def test_pipeline_fails_fast_without_checkpoint(tmp_path):
    img_dir, _ = make_scene(tmp_path)
    with pytest.raises(FileNotFoundError, match="learned_matcher.checkpoint"):
        run(img_dir, "x", Config(assoc="learned", out_dir=tmp_path / "o"))
