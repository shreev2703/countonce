"""Incremental counting engine (A5): add one photo at a time, keep object IDs stable.

``count_incremental(state, photo) -> state`` detects on the new photo only (earlier detections are
cached), re-runs the reconstructor on the growing photo set, re-lifts and re-associates everything
with the configured associator (v4 by default), then maps the fresh instances onto the objects the
user has already seen:

1. Each reconstruction lives in its own arbitrary world frame (VGGT is re-run, so scale and pose
   drift between calls). The new frame is aligned to the session's reference frame from the cameras
   both share (rotation from relative camera rotations, scale/translation from camera centres).
2. A new instance is matched to an existing object by distance in the reference frame relative to
   the object size (greedy, closest first), with shared detection ids as a tie-break and a rescue.
3. Unmatched instances get a fresh id from a counter that only goes up. Nothing is ever removed:
   an object the new reconstruction no longer supports stays (``stale``); an old object that the
   associator has merged into another becomes an alias (``merged_into``) and stops being counted,
   but keeps its id forever.

``IncrementalState.count`` is the number of active (non-alias) objects.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from countonce.config import Config
from countonce.detect.base import filter_by_score
from countonce.lift import lift_detections
from countonce.merge.base import Associator
from countonce.types import Detection, Frame, Instance, LiftedDetection, Recon

Lifter = Callable[[Sequence[Detection], Recon, dict[int, Frame]], list[LiftedDetection]]


@dataclass
class TrackedObject:
    id: int
    xyz: np.ndarray  # reference frame
    size: float  # reference-frame units
    members: set[str] = field(default_factory=set)
    n_views: int = 1
    first_photo: int = 0  # index of the photo that created it
    last_seen: int = 0  # latest photo count at which the reconstruction supported it
    stale: bool = False  # not supported by the latest reconstruction
    merged_into: int | None = None  # alias: counted under the target id

    @property
    def active(self) -> bool:
        return self.merged_into is None


@dataclass
class IncrementalConfig:
    match_radius: float = 1.5  # max centre distance / object size to reuse an id
    min_overlap: float = 0.5  # shared-detection fraction that rescues a far match
    alias_radius: float = 1.0  # unmatched old object this close to a matched one is an alias


@dataclass
class IncrementalEngine:
    """The non-data parts of a session: models and settings (shared across state copies)."""

    detector: Any
    reconstructor: Any
    prompt: str
    config: Config = field(default_factory=lambda: Config(assoc="v4"))
    inc: IncrementalConfig = field(default_factory=IncrementalConfig)
    associator: Associator | None = None
    lifter: Lifter | None = None

    def make_associator(self) -> Associator:
        if self.associator is not None:
            return self.associator
        from countonce.pipeline import _make_associator

        return _make_associator(self.config, float(self.config.merge_k))

    def lift(
        self, dets: Sequence[Detection], recon: Recon, fmap: dict[int, Frame]
    ) -> list[LiftedDetection]:
        if self.lifter is not None:
            return self.lifter(dets, recon, fmap)
        from countonce.pipeline import lift_kwargs

        return lift_detections(dets, recon, fmap, **lift_kwargs(self.config, recon))


@dataclass
class IncrementalState:
    engine: IncrementalEngine
    frames: list[Frame] = field(default_factory=list)
    detections: dict[int, list[Detection]] = field(default_factory=dict)  # by frame id
    objects: dict[int, TrackedObject] = field(default_factory=dict)
    next_id: int = 0
    centres: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # ref frame
    rotations: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))  # ref->camera
    history: list[dict[str, float]] = field(default_factory=list)

    @property
    def count(self) -> int:
        return sum(1 for o in self.objects.values() if o.active)

    @property
    def n_photos(self) -> int:
        return len(self.frames)

    def resolve(self, obj_id: int) -> int:
        """Follow aliases to the id the object is currently counted under."""
        while (m := self.objects[obj_id].merged_into) is not None:
            obj_id = m
        return obj_id

    def active_objects(self) -> list[TrackedObject]:
        return sorted((o for o in self.objects.values() if o.active), key=lambda o: o.id)


def new_state(
    detector: Any,
    reconstructor: Any,
    prompt: str,
    config: Config | None = None,
    **engine_kw: Any,
) -> IncrementalState:
    cfg = config if config is not None else Config(assoc="v4")
    return IncrementalState(IncrementalEngine(detector, reconstructor, prompt, cfg, **engine_kw))


# ---------------------------------------------------------------------------- alignment
def _centres_rotations(recon: Recon) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(recon.extrinsics[:, :, :3], dtype=np.float64)
    t = np.asarray(recon.extrinsics[:, :, 3], dtype=np.float64)
    return -np.einsum("nji,nj->ni", r, t), r  # c = -R^T t


@dataclass
class Similarity:
    """x_ref = s * Q @ x_new + b."""

    s: float
    q: np.ndarray
    b: np.ndarray

    def point(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.s * (self.q @ x) + self.b)


def align_to_reference(
    ref_centres: np.ndarray, ref_rot: np.ndarray, recon: Recon, n_common: int
) -> Similarity:
    """Similarity mapping the new reconstruction's world onto the reference frame.

    Uses the first ``n_common`` cameras (the photos already in the session). With one common
    camera the scale is unobservable and stays 1.
    """
    c_new, r_new = _centres_rotations(recon)
    c_new, r_new = c_new[:n_common], r_new[:n_common]
    # R_ref Q x = R_new x for every camera  ->  Q = mean(R_ref^T R_new), projected onto SO(3)
    m = sum(ref_rot[i].T @ r_new[i] for i in range(n_common)) / n_common
    u, _, vt = np.linalg.svd(m)
    q = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    s = 1.0
    if n_common >= 2:
        a = (c_new - c_new.mean(0)) @ q.T
        d = ref_centres[:n_common] - ref_centres[:n_common].mean(0)
        den = float((a * a).sum())
        if den > 1e-12:
            s = max(float((a * d).sum()) / den, 1e-9)
    b = ref_centres[:n_common].mean(0) - s * (q @ c_new.mean(0))
    return Similarity(s, q, b)


# ---------------------------------------------------------------------------- matching
def _match(
    state: IncrementalState, inst: list[Instance], sim: Similarity
) -> tuple[dict[int, int], dict[int, int]]:
    """Greedy match of new instances to existing active objects.

    Returns ``(inst_index -> object id, unmatched_old_id -> matched object id it aliases)``.
    """
    inc = state.engine.inc
    old = state.active_objects()
    pos = [sim.point(np.asarray(i.xyz, dtype=np.float64)) for i in inst]
    size = [float(i.size) * sim.s for i in inst]
    cands: list[tuple[float, int, int]] = []
    for a, i in enumerate(inst):
        mem = set(i.members)
        for o in old:
            dist = float(np.linalg.norm(pos[a] - o.xyz)) / max(size[a], o.size, 1e-12)
            shared = len(mem & o.members)
            jac = shared / max(len(mem | o.members), 1)
            if dist <= inc.match_radius or jac >= inc.min_overlap:
                cands.append((dist - 0.25 * jac, a, o.id))
    cands.sort()
    got: dict[int, int] = {}
    used: set[int] = set()
    for _, a, oid in cands:
        if a in got or oid in used:
            continue
        got[a] = oid
        used.add(oid)
    aliases: dict[int, int] = {}
    for o in old:
        if o.id in used:
            continue
        best: tuple[float, int] | None = None
        for a, oid in got.items():
            d = float(np.linalg.norm(pos[a] - o.xyz)) / max(size[a], o.size, 1e-12)
            if d <= inc.alias_radius and (best is None or d < best[0]):
                best = (d, oid)
        if best is not None:
            aliases[o.id] = best[1]
    return got, aliases


# ---------------------------------------------------------------------------- main step
def count_incremental(state: IncrementalState, new_photo: Path | str | Frame) -> IncrementalState:
    """Add one photo; returns the next state (the input state is left untouched)."""
    t0 = time.perf_counter()
    eng = state.engine
    nxt = copy.copy(state)
    nxt.frames = list(state.frames)
    nxt.detections = {k: list(v) for k, v in state.detections.items()}
    nxt.objects = copy.deepcopy(state.objects)
    nxt.history = list(state.history)

    idx = len(state.frames)
    if isinstance(new_photo, Frame):
        frame = replace(new_photo, id=idx)
    else:
        from countonce.pipeline import make_frames

        frame = replace(make_frames([Path(new_photo)])[0], id=idx)
    nxt.frames.append(frame)

    t1 = time.perf_counter()
    raw = eng.detector.detect([frame], eng.prompt)
    nxt.detections[idx] = filter_by_score(raw, eng.config.score_threshold)
    t_det = time.perf_counter() - t1

    t1 = time.perf_counter()
    recon: Recon = eng.reconstructor.reconstruct(nxt.frames)
    t_rec = time.perf_counter() - t1
    if recon.n_views != len(nxt.frames):
        raise ValueError(f"reconstructor returned {recon.n_views} views for {len(nxt.frames)}")

    c_new, r_new = _centres_rotations(recon)
    if idx == 0:
        sim = Similarity(1.0, np.eye(3), np.zeros(3))
        nxt.centres, nxt.rotations = c_new, r_new
    else:
        sim = align_to_reference(state.centres, state.rotations, recon, idx)
        # earlier cameras keep their reference pose; the new one is expressed in that frame
        nxt.centres = np.vstack([state.centres, sim.point(c_new[idx])[None]])
        # R_ref(new cam) = R_new Q^T  (camera sees x_ref via x_new = Q^-1 (x_ref - b) / s)
        nxt.rotations = np.concatenate([state.rotations, (r_new[idx] @ sim.q.T)[None]], axis=0)

    fmap = {f.id: f for f in nxt.frames}
    dets = [d for f in nxt.frames for d in nxt.detections[f.id]]
    t1 = time.perf_counter()
    lifted = eng.lift(dets, recon, fmap) if dets else []
    res = eng.make_associator().associate(lifted, recon, fmap) if lifted else None
    t_assoc = time.perf_counter() - t1

    instances = list(res.instances) if res is not None else []
    got, aliases = _match(nxt, instances, sim) if instances else ({}, {})
    seen: set[int] = set()
    for a, inst in enumerate(instances):
        xyz = sim.point(np.asarray(inst.xyz, dtype=np.float64))
        size = float(inst.size) * sim.s
        if a in got:
            o = nxt.objects[got[a]]
            o.xyz, o.size = xyz, size  # follow the latest, best-supported estimate
            o.members |= set(inst.members)
            o.n_views = max(o.n_views, int(inst.n_views))
        else:
            o = TrackedObject(
                nxt.next_id, xyz, size, set(inst.members), int(inst.n_views), idx, idx
            )
            nxt.objects[o.id] = o
            nxt.next_id += 1
        o.last_seen, o.stale = idx + 1, False
        seen.add(o.id)
    for old_id, target in aliases.items():
        nxt.objects[old_id].merged_into = target
        nxt.objects[target].members |= nxt.objects[old_id].members
    for o in nxt.objects.values():
        if o.active and o.id not in seen:
            o.stale = True

    nxt.history.append(
        {
            "n_photos": float(idx + 1),
            "count": float(nxt.count),
            "detect_s": t_det,
            "recon_s": t_rec,
            "associate_s": t_assoc,
            "total_s": time.perf_counter() - t0,
        }
    )
    return nxt
