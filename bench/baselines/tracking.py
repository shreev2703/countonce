"""2D multi-frame tracking baseline: count unique track ids across ordered frames.

The reviewer's first question is "why not just track?". This baseline answers it with the
detections CountOnce already uses: per-frame boxes + scores go through a tracker
(``bench.baselines_track.bytetrack``, IoU + constant-velocity Kalman, two-stage association) and
the count is the number of distinct track ids. A tracker needs ordered, temporally dense frames,
so unlike ``Sum``/``Max``/``Median`` it consumes boxes, not per-image counts.

``tracker`` is the hook for other backends (e.g. SAM 2 video mode via
``bench.baselines_track.Sam2Tracker``): any callable mapping a frame list to one id array per
frame. The default is ByteTrack; nothing here imports torch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from bench.baselines_track import ByteTrackParams, FrameDets, bytetrack

TrackerFn = Callable[[Sequence[FrameDets]], list[np.ndarray]]


def default_tracker(params: ByteTrackParams | None = None) -> TrackerFn:
    """ByteTrack (IoU-Kalman) as a ``TrackerFn``."""
    return lambda frames: bytetrack(frames, params)


def count_unique_tracks(
    frames: Sequence[FrameDets],
    tracker: TrackerFn | None = None,
    keep: Sequence[Sequence[bool]] | None = None,
) -> int:
    """Distinct track ids over ordered ``frames`` (each ``(boxes xyxy, scores)``).

    ``keep`` optionally flags, per frame and detection, the ones inside the region of interest
    (the id is counted only if some kept detection carries it). Detections no track owns (id -1)
    are never counted. No frames gives 0.
    """
    if not frames:
        return 0
    ids = (tracker or default_tracker())(frames)
    if len(ids) != len(frames):
        raise ValueError("tracker must return one id array per frame")
    seen: set[int] = set()
    for t, frame_ids in enumerate(ids):
        flags = keep[t] if keep is not None else None
        for j, tid in enumerate(np.asarray(frame_ids, int)):
            if tid >= 0 and (flags is None or flags[j]):
                seen.add(int(tid))
    return len(seen)
