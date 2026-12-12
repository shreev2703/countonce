import pytest

from synth.sparsecount_episodes import build_split, scene_to_episode, scenes_for_split


def test_test_split_refused(tmp_path):
    with pytest.raises(PermissionError):
        build_split("test", tmp_path)


def test_manifest_splits_disjoint():
    tr, va = set(scenes_for_split("train")), set(scenes_for_split("val"))
    assert tr and va and not tr & va


def test_episode_from_render_has_consistent_identities():
    from pathlib import Path

    p = Path("data/sparsecount_full") / f"{scenes_for_split('val')[0]}.npz"
    if not p.is_file():
        pytest.skip("renders not present")
    ep = scene_to_episode(p, uv_sigma_px=0, depth_rel_sigma=0)
    assert ep.n_detections > 0 and ep.true_count() <= ep.n_instances
    assert ep.K[0, 0, 0] > 300  # rescaled to the 640 px reference
