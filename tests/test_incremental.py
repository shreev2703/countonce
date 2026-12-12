"""Incremental engine (countonce/incremental.py): stub recon + known-camera synthetic scenes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_triangulate_v4 import F, H, W, make_recon, objects

from countonce.config import Config
from countonce.detect.base import FakeDetector
from countonce.incremental import count_incremental, new_state
from countonce.merge.triangulate import V4Associator, V4Config
from countonce.types import Detection, Frame, LiftedDetection, Recon

SIZE = 0.25


def _frame(i: int) -> Frame:
    return Frame(id=i, path=Path(f"v{i}.png"), width=W, height=H, sha256=f"s{i}")


class StubScene:
    """Known cameras + point objects; the reconstructor re-draws the world frame every call
    (random similarity transform), like a re-run VGGT would."""

    def __init__(
        self, n_views: int, n_obj: int, seed: int, drift: bool = True, lift_noise: float = 0.0
    ) -> None:
        self.lift_noise = lift_noise
        self.true = make_recon(n_views)
        self.pts = objects(n_obj, seed)
        self.rng = np.random.default_rng(seed + 100)
        self.drift = drift
        self.calls = 0
        self.xf = (1.0, np.eye(3), np.zeros(3))
        self.boxes: dict[int, dict[int, tuple[float, float, float, float]]] = {}
        for v in range(n_views):
            r, t = self.true.extrinsics[v, :, :3], self.true.extrinsics[v, :, 3]
            self.boxes[v] = {}
            for o, p in enumerate(self.pts):
                cam = r @ p + t
                uv = (self.true.intrinsics[v] @ cam)[:2] / cam[2]
                half = SIZE * F / cam[2] / 2
                if half < uv[0] < W - half and half < uv[1] < H - half:
                    self.boxes[v][o] = (uv[0] - half, uv[1] - half, uv[0] + half, uv[1] + half)

    def detector(self) -> FakeDetector:
        scene = self
        det = FakeDetector()

        def detect(frames, prompt, exemplars=None):  # ids "v:o" tie a box to its real object
            return [
                Detection(f"{f.id}:{o}", f.id, 0.9, np.array(b))
                for f in frames
                for o, b in scene.boxes[f.id].items()
            ]

        det.detect = detect  # type: ignore[method-assign]
        return det

    def reconstruct(self, frames: list[Frame]) -> Recon:
        self.calls += 1
        n = len(frames)
        if self.drift:
            s = float(self.rng.uniform(0.5, 3.0))
            q, _ = np.linalg.qr(self.rng.normal(size=(3, 3)))
            q *= np.sign(np.linalg.det(q))
            b = self.rng.normal(size=3) * 2
        else:
            s, q, b = 1.0, np.eye(3), np.zeros(3)
        self.xf = (s, q, b)
        ext = []
        for v in range(n):
            r, t = self.true.extrinsics[v, :, :3], self.true.extrinsics[v, :, 3]
            c2 = s * q @ (-r.T @ t) + b
            r2 = r @ q.T
            ext.append(np.hstack([r2, (-r2 @ c2)[:, None]]))
        return Recon(
            backbone="vggt",
            intrinsics=self.true.intrinsics[:n],
            extrinsics=np.array(ext),
            depth=np.ones((n, H, W)),
            depth_conf=np.ones((n, H, W)),
            world_points=np.zeros((n, H, W, 3)),
            world_points_conf=np.ones((n, H, W)),
        )

    def lifter(self, dets, recon, fmap):
        s, q, b = self.xf
        rng = np.random.default_rng(len(dets))
        return [
            LiftedDetection(
                d,
                s * q @ self.pts[int(d.id.split(":")[1])]
                + b
                + rng.normal(0, self.lift_noise * SIZE * s, 3),
                SIZE * s,
                0.9,
            )
            for d in dets
        ]


def _state(scene: StubScene):
    return new_state(
        scene.detector(),
        scene,
        "x",
        Config(assoc="v4", score_threshold=0.5),
        associator=V4Associator(V4Config(use_appearance=False)),
        lifter=scene.lifter,
    )


def _run(scene: StubScene):
    st = _state(scene)
    states = []
    for _ in range(scene.true.n_views):
        st = count_incremental(st, _frame(len(st.frames)))
        states.append(st)
    return states


@pytest.mark.parametrize(("n_views", "n_obj", "seed"), [(6, 8, 1), (8, 12, 2), (10, 10, 3)])
def test_one_by_one_matches_batch_and_ids_stable(n_views, n_obj, seed):
    scene = StubScene(n_views, n_obj, seed)
    states = _run(scene)

    batch_scene = StubScene(n_views, n_obj, seed, drift=False)
    recon = batch_scene.reconstruct([_frame(v) for v in range(n_views)])
    dets = batch_scene.detector().detect([_frame(v) for v in range(n_views)], "x")
    lifted = batch_scene.lifter(dets, recon, {})
    batch = len(V4Associator(V4Config(use_appearance=False)).associate(lifted, recon).instances)
    assert abs(states[-1].count - batch) <= 1

    prev_ids: set[int] = set()
    identity: dict[int, int] = {}
    for st in states:
        ids = set(st.objects)
        assert prev_ids <= ids  # nothing removed
        assert ids == set(range(st.next_id))  # monotone counter: no reuse, no gaps
        for i, o in st.objects.items():
            real = {int(m.split(":")[1]) for m in o.members}
            if len(real) == 1:
                (g,) = real
                assert identity.setdefault(i, g) == g  # an id keeps pointing at one real object
        prev_ids = ids
    mid, last = states[len(states) // 2], states[-1]
    for i in mid.objects:  # earlier ids are still counted, directly or as an alias
        assert last.objects[last.resolve(i)].active


def test_world_frame_drift_does_not_spawn_duplicates():
    states = _run(StubScene(8, 10, 5, drift=True))
    assert states[-1].count <= 11
    assert max(s.count for s in states) <= 12


def test_state_is_not_mutated_and_history_recorded():
    scene = StubScene(5, 6, 7)
    st0 = _state(scene)
    st1 = count_incremental(st0, _frame(0))
    st2 = count_incremental(st1, _frame(1))
    assert (st0.n_photos, st1.n_photos, st2.n_photos) == (0, 1, 2)
    assert len(st1.history) == 1 and len(st2.history) == 2
    assert st2.history[-1]["recon_s"] >= 0 and st2.history[-1]["total_s"] > 0


def test_reconstruction_view_mismatch_raises():
    scene = StubScene(3, 3, 1)
    st = _state(scene)
    scene.reconstruct = lambda frames: StubScene.reconstruct(scene, frames + frames)  # type: ignore
    with pytest.raises(ValueError, match="views"):
        count_incremental(st, _frame(0))


def test_noisy_single_view_lifts_keep_ids_and_count():
    """Early photos only have depth-lifted positions (wrong by ~half an object); ids must survive
    the later, triangulated re-association."""
    scene = StubScene(8, 10, 4, lift_noise=0.5)
    states = _run(scene)
    assert abs(states[-1].count - 10) <= 1
    identity: dict[int, int] = {}
    for st in states:
        for i, o in st.objects.items():
            real = {int(m.split(":")[1]) for m in o.members}
            if len(real) == 1:
                assert identity.setdefault(i, next(iter(real))) == next(iter(real))
    assert all(set(a.objects) <= set(b.objects) for a, b in zip(states, states[1:], strict=False))


def test_cli_count_incremental_tiny_scene(tmp_path):
    import json
    import subprocess
    import sys

    scene = Path(__file__).resolve().parents[1] / "examples" / "tiny_scene"
    gt = json.loads((scene / "scene.json").read_text())["gt_count"]
    proc = subprocess.run(
        [sys.executable, "-m", "countonce.cli", "count", str(scene), "--incremental",
         "--prompt", "red sphere", "--detector", "color_blob", "--backbone", "fixture",
         "--out", str(tmp_path / "o")],
        capture_output=True, text=True, timeout=180, check=False,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("photo ")]
    assert len(lines) == 5
    assert f"red sphere: {gt} (incremental, 5 photos)" in proc.stdout
