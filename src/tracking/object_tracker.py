"""
FairStrike - object_tracker.py
Lightweight centroid tracker: nearest-neighbour matching + distance threshold + track IDs.

Tracks position, velocity, speed and last_seen. No ML tracker (CPU friendly).
LIMITATION: if coins cross or overlap, track IDs can be swapped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from src.objects.detection_common import Detection, Point, distance


@dataclass
class Track:
    """Ek tracked object."""

    track_id: int
    kind: str
    position: Point
    last_seen: int
    velocity: Tuple[float, float] = (0.0, 0.0)
    hits: int = 1
    missed: int = 0  # frames since last detection (0 = currently visible)
    history: List[Point] = field(default_factory=list)

    @property
    def group(self) -> str:
        return "striker" if self.kind == "striker" else "coin"

    @property
    def speed(self) -> float:
        """Smoothed speed (pixels / frame)."""
        return math.hypot(self.velocity[0], self.velocity[1])

    @property
    def visible(self) -> bool:
        return self.missed == 0


class ObjectTracker:
    """Frame-by-frame tracker."""

    def __init__(
        self,
        max_distance: float = 45.0,
        max_missed: int = 30,
        smoothing: float = 0.6,
        striker_max_distance: float = 140.0,
        striker_max_missed: int = 8,
    ) -> None:
        self.max_distance = max_distance
        self.striker_max_distance = striker_max_distance
        self.max_missed = max_missed
        self.striker_max_missed = max(2, int(striker_max_missed))
        self.smoothing = smoothing
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    @property
    def tracks(self) -> List[Track]:
        return sorted(self._tracks.values(), key=lambda t: t.track_id)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def purge_missed_tracks(self, group: Optional[str] = None) -> None:
        """Drop vanished tracks (missed > 0) so dead objects from a finished shot never linger."""
        for track_id in list(self._tracks):
            track = self._tracks[track_id]
            if track.missed > 0 and (group is None or track.group == group):
                del self._tracks[track_id]

    def update(self, detections: Sequence[Detection], frame_index: int) -> List[Track]:
        """Update tracks using the detections of a new frame."""
        pairs = []
        for det_i, det in enumerate(detections):
            thresh = self.striker_max_distance if det.group == "striker" else self.max_distance
            for track in self._tracks.values():
                if track.group != det.group:
                    continue
                d_curr = distance(track.position, det.center)
                d_match = d_curr
                eff_thresh = thresh
                # For already-moving tracks (including 1-2 frame brief occlusion/blur),
                # predict next position using smoothed velocity so fast coins retain identity.
                if det.group != "striker" and track.missed <= 2 and track.hits >= 1 and track.speed >= 3.0:
                    steps = 1 + track.missed
                    pred = (
                        track.position[0] + track.velocity[0] * steps,
                        track.position[1] + track.velocity[1] * steps,
                    )
                    d_pred = distance(pred, det.center)
                    d_match = min(d_curr, d_pred)
                    eff_thresh = min(95.0, thresh + min(50.0, track.speed * 1.15 * steps))
                if d_match <= eff_thresh:
                    pairs.append((d_match, det_i, track.track_id))
        pairs.sort()

        used_dets, used_tracks = set(), set()
        for d, det_i, track_id in pairs:  # greedy nearest-neighbour
            if det_i in used_dets or track_id in used_tracks:
                continue
            used_dets.add(det_i)
            used_tracks.add(track_id)
            self._update_track(self._tracks[track_id], detections[det_i], frame_index)

        for det_i, det in enumerate(detections):
            if det_i not in used_dets:
                self._create_track(det, frame_index)

        for track_id in list(self._tracks):
            track = self._tracks[track_id]
            if track_id not in used_tracks and track.last_seen != frame_index:
                track.missed += 1
                if track.missed <= 2:
                    track.velocity = (track.velocity[0] * 0.7, track.velocity[1] * 0.7)
                else:
                    track.velocity = (0.0, 0.0)
                limit = self.striker_max_missed if track.group == "striker" else self.max_missed
                if track.missed > limit:
                    del self._tracks[track_id]
        return self.tracks

    def _create_track(self, det: Detection, frame_index: int) -> None:
        track = Track(self._next_id, det.kind, det.center, frame_index, history=[det.center])
        self._tracks[self._next_id] = track
        self._next_id += 1

    def _update_track(self, track: Track, det: Detection, frame_index: int) -> None:
        frames = max(1, frame_index - track.last_seen)
        dx = det.center[0] - track.position[0]
        dy = det.center[1] - track.position[1]
        step_dist = math.hypot(dx, dy)
        # Filter sub-pixel / HoughCircles quantization jitter (<= 1.8 px/frame)
        # so stationary pieces decay to zero speed instead of oscillating near thresholds.
        if step_dist <= 1.8 * frames:
            raw_vx, raw_vy = 0.0, 0.0
        else:
            raw_vx = dx / frames
            raw_vy = dy / frames
        a = self.smoothing
        track.velocity = (a * raw_vx + (1 - a) * track.velocity[0], a * raw_vy + (1 - a) * track.velocity[1])
        track.position = det.center
        track.kind = det.kind
        track.last_seen = frame_index
        track.hits += 1
        track.missed = 0
        track.history.append(det.center)
        del track.history[:-30]
