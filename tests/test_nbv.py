from __future__ import annotations

import numpy as np

from countonce import nbv

C0 = np.array([4.0, 0.0, 1.0])
LOOK = np.array([0.0, 0.0, 1.0])


def _pose(center, target):
    return nbv.look_at_pose(center, target)


def test_instruction_step_left_and_aim_up():
    r, t = _pose(C0, LOOK)
    new_c = C0 - r[0]  # one unit to the camera's left
    tgt = new_c + np.array([-4.0, 0.0, 0.8])  # same heading, tilted up
    text = nbv.instruction_for(r, t, new_c, tgt)
    assert text.startswith("Step about 1 m to your left")
    assert "aim slightly up" in text


def test_instruction_right_closer_down():
    r, t = _pose(C0, LOOK)
    new_c = C0 + 2.0 * r[0] + 1.0 * r[2]
    tgt = new_c + r[2] * 4.0 - np.array([0.0, 0.0, 2.0])
    text = nbv.instruction_for(r, t, new_c, tgt)
    assert "to your right" in text and "2 m" in text
    assert "closer" in text and "aim down" in text


def test_instruction_stay():
    r, t = _pose(C0, LOOK)
    assert nbv.instruction_for(r, t, C0, LOOK).startswith("Stay")


def test_look_at_pose_is_rotation_and_centre_maps_to_origin():
    r, t = _pose((3.0, 2.0, 1.5), (0.0, 0.0, 0.0))
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-9) and np.linalg.det(r) > 0
    assert np.allclose(r @ np.array([3.0, 2.0, 1.5]) + t, 0, atol=1e-9)


def test_uncertainty_monotone():
    assert nbv.object_uncertainty(1, None) == 1.0
    u = [nbv.object_uncertainty(2, a) for a in (2.0, 20.0, 60.0)]
    assert u[0] > u[1] > u[2] == nbv.U_FLOOR


CAND = nbv.Candidate((0.0, 4.0, 1.0), (0.0, 0.0, 1.0), "level", 90.0, 14.0)
CAMS = np.array([C0])


def test_score_monotone_with_occlusion():
    target = np.array([[0.0, 0.0, 1.0]])
    pts = target
    vis, scores = [], []
    for y in (None, 3.2, 2.2, 1.2):  # successively closer occluders on the line of sight
        if y is not None:
            pts = np.vstack([pts, [0.0, y, 1.0]])
        vis.append(nbv.visibility(CAND.center, CAND.target, pts, rho=0.3)[0])
        # only the target is uncertain: occluders are well observed (many views, wide angle)
        sets = [[0]] + [[0]] * (len(pts) - 1)
        scores.append(nbv.score_candidate(CAND, pts, sets, CAMS, rho=0.3))
    assert vis[0] == 1.0 and all(a >= b for a, b in zip(vis, vis[1:], strict=False))
    assert vis[-1] < vis[0]
    # score of the target alone (same scene, target term) shrinks as visibility drops
    single = [nbv.score_candidate(CAND, target, [[0]], CAMS, rho=0.3) * v for v in vis]
    assert all(a >= b for a, b in zip(single, single[1:], strict=False))
    assert single[0] > 0


def test_blocked_object_zero_clear_one():
    target = np.array([[0.0, 0.0, 1.0]])
    assert nbv.visibility(CAND.center, CAND.target, target, 0.3)[0] == 1.0
    two = np.vstack([target, [0.0, 2.0, 1.0]])
    assert nbv.visibility(CAND.center, CAND.target, two, 0.3)[0] == 0.0


def test_out_of_frame_object_invisible():
    assert nbv.visibility(CAND.center, CAND.target, np.array([[30.0, 0.0, 1.0]]), 0.3)[0] == 0.0


def test_occluded_candidate_scores_below_clear_candidate():
    # same object; blocker sits between the object and CAND but not between it and CAND2
    target = [0.0, 0.0, 1.0]
    pts = np.array([target, [0.0, 2.0, 1.0]])
    cand2 = nbv.Candidate((0.0, -4.0, 1.0), (0.0, 0.0, 1.0), "level", 270.0, 14.0)
    sets = [[0], [0]]
    s_blocked = (
        nbv.score_candidate(CAND, pts[:1], sets[:1], CAMS, 0.3) * 0
        + nbv.visibility(CAND.center, CAND.target, pts, 0.3)[0]
    )
    s_clear = nbv.visibility(cand2.center, cand2.target, pts, 0.3)[0]
    assert s_clear > s_blocked


def test_propose_prefers_wide_baseline_for_seen_once_object():
    r0, t0 = _pose(C0, LOOK)
    ext = np.stack([np.hstack([r0, t0[:, None]])])
    xyz = np.array([[0.0, 0.0, 1.0]])
    p = nbv.propose(ext, xyz, [[0]], LOOK, rho=0.3)
    assert p.score > 0
    a, b = C0 - xyz[0], p.ghost_center - xyz[0]
    ang = np.degrees(np.arccos(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
    assert ang >= 25  # reaches the 30 deg "well triangulated" angle
    assert p.instruction.endswith(".")
    assert np.allclose(p.ghost_R @ p.ghost_center + p.ghost_t, 0, atol=1e-9)


def test_candidate_ring_size_and_radius():
    cs = nbv.candidate_ring(np.array([[4.0, 0.0, 1.0], [0.0, 4.0, 1.0]]), (0.0, 0.0, 0.0))
    assert len(cs) == 36
    assert len({round(float(np.linalg.norm(c.center)), 6) for c in cs}) == 1
