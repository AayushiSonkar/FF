"""
FairStrike - shot_detector.py
Shot state machine (simple and explainable):

READY -> STRIKER_MOVING -> OBJECTS_MOVING -> (objects stop) -> SHOT COMPLETE -> READY

Input: tracks from the tracker. Works with frame-to-frame speed thresholds.
LIMITATIONS (honest):
- This is not a physics simulation, only motion thresholds.
- Speed is in pixels/frame: thresholds may need tuning if the frame rate changes.
- If the striker is only moved by hand (placement adjustment), it is cancelled as "not a shot".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from src.board.board_calibration import (
    BOARD_VIEW_SIZE,
    classify_baseline_side_stable,
    get_striker_baseline_side,
    pocket_centers,
    pocket_radius,
)
from src.objects.detection_common import Point, distance
from src.tracking.object_tracker import Track


class ShotState(str, Enum):
    READY = "READY"
    STRIKER_MOVING = "STRIKER_MOVING"
    OBJECTS_MOVING = "OBJECTS_MOVING"


@dataclass(frozen=True)
class ShotParams:
    move_threshold: float = 3.5   # px/frame: above this = "moving"
    stop_threshold: float = 2.6   # px/frame: below this = "stopped" (filters camera noise 0.5-2.2px)
    stop_frames: int = 4          # consecutive still frames required to confirm shot completion
    max_shot_frames: int = 100    # maximum shot duration (~4s at 25fps) before forced completion


@dataclass
class ShotInfo:
    """Structured information about one completed shot."""

    shot_number: int
    status: str  # "complete" or "timeout"
    start_frame: int
    end_frame: int
    striker_start: Optional[Point]
    striker_end: Optional[Point]
    striker_visible_at_end: bool
    max_striker_speed: float
    moved_coin_ids: List[int] = field(default_factory=list)
    lost_coin_ids: List[int] = field(default_factory=list)
    pocketed_coins: List[str] = field(default_factory=list)
    pocketed_coin_details: List[Dict] = field(default_factory=list)
    coins_before: int = 0
    coins_after: int = 0
    anomalies: List[str] = field(default_factory=list)
    baseline_side: str = "unknown"   # "player1", "player2", or "unknown" (from pre-shot striker position)
    start_timestamp: str = ""
    completion_timestamp: str = ""

    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["duration_frames"] = self.duration_frames
        return data


class ShotDetector:
    """Detects shots from tracks."""

    def __init__(self, params: ShotParams = ShotParams()) -> None:
        self.params = params
        self.state = ShotState.READY
        self.shot_count = 0
        self._reset_cycle()
        self._ready_striker_pos: Optional[Point] = None
        self._ready_coin_ids: List[int] = []
        self._ready_baseline_side: str = "unknown"
        self._ready_positions_history: List[Point] = []  # for stable classification
        self._ready_still_frames: int = 0
        self._start_timestamp: str = ""

    def _reset_cycle(self) -> None:
        self._start_frame = 0
        self._still_frames = 0
        self._moved_coins: set = set()
        self._max_striker_speed = 0.0
        self._striker_id: Optional[int] = None
        self._last_striker_pos: Optional[Point] = None
        self._start_striker_pos: Optional[Point] = None
        self._coin_ids_before: List[int] = []
        self._coin_kinds: Dict[int, str] = {}
        self._last_coin_positions: Dict[int, Point] = {}
        self._coin_start_positions: Dict[int, Point] = {}
        self._shot_baseline_side: str = "unknown"   # locked when shot starts
        self._frame_drop_detected: bool = False
        self._last_frame_index: Optional[int] = None

    def reset(self) -> None:
        self.state = ShotState.READY
        self.shot_count = 0
        self._reset_cycle()
        self._ready_striker_pos = None
        self._ready_coin_ids = []
        self._ready_baseline_side = "unknown"
        self._ready_positions_history = []
        self._ready_still_frames = 0
        self._start_timestamp = ""

    @staticmethod
    def _pick_striker(tracks: Sequence[Track]) -> Optional[Track]:
        strikers = [t for t in tracks if t.group == "striker"]
        if not strikers:
            return None
        # Prefer currently visible striker tracks; fall back to most-hits only if none visible
        visible_strikers = [t for t in strikers if t.visible]
        if visible_strikers:
            return max(visible_strikers, key=lambda t: t.hits)
        return max(strikers, key=lambda t: t.hits)

    def update(self, tracks: Sequence[Track], frame_index: int) -> Optional[ShotInfo]:
        """Call once per frame. Returns ShotInfo when a shot ends, otherwise None."""
        if getattr(self, "_last_frame_index", None) is not None:
            if frame_index - self._last_frame_index > 2:
                self._frame_drop_detected = True
        self._last_frame_index = frame_index

        striker = self._pick_striker(tracks)
        coins = [t for t in tracks if t.group == "coin"]
        visible_coins = [c for c in coins if c.visible]

        if self.state == ShotState.READY:
            return self._update_ready(striker, visible_coins, frame_index)

        if striker is not None and striker.visible:
            self._striker_id = striker.track_id
            self._last_striker_pos = striker.position
            self._max_striker_speed = max(self._max_striker_speed, striker.speed)
        for coin in visible_coins:
            if coin.speed > self.params.move_threshold:
                self._moved_coins.add(coin.track_id)

        if self.state == ShotState.STRIKER_MOVING:
            return self._update_striker_moving(striker, visible_coins, frame_index)
        return self._update_objects_moving(striker, visible_coins, frame_index)

    def _update_ready(self, striker: Optional[Track], coins: List[Track], frame_index: int) -> None:
        if striker is None or not striker.visible:
            self._ready_still_frames = 0
            self._ready_striker_pos = None
            self._ready_baseline_side = "unknown"
            return None
        if striker.speed <= self.params.move_threshold:
            self._ready_still_frames += 1
            self._ready_striker_pos = striker.position
            self._ready_coin_ids = [c.track_id for c in coins]
            # Track position history for stable baseline classification
            self._ready_positions_history.append(striker.position)
            if len(self._ready_positions_history) > 15:
                self._ready_positions_history = self._ready_positions_history[-15:]
            # Update baseline side continuously while READY
            self._ready_baseline_side = get_striker_baseline_side(striker.position)
            for c in coins:
                self._coin_kinds[c.track_id] = c.kind
                self._last_coin_positions[c.track_id] = c.position
            return None

        # Striker moved fast -> only start shot if striker was settled/still before
        # If striker was never settled (e.g. hand carrying across board or fast jitter on appearance),
        # ignore this motion and do NOT start a shot.
        # Note: baseline_side may be "unknown" here (wrong placement) – that is handled downstream
        # by the rule engine (R002 foul). We only block shots where the striker was NEVER settled.
        if self._ready_still_frames < 2 or self._ready_striker_pos is None:
            return None

        # Guard against tracker jumps: if the striker's current fast-moving position
        # is very far from where it was settled (e.g. hand carried the striker from
        # the previous settled position to a new one), it is a hand-carrying event,
        # not a shot being taken from the settled position.
        # A real shot starts from the settled spot and moves gradually; a hand carry
        # causes the tracker to see the striker jump > 90px in a single frame.
        if striker is not None and striker.visible:
            jump = distance(self._ready_striker_pos, striker.position)
            if jump > 90.0:
                # Tracker jump: hand carried the striker to a new position.
                # Reset so the new position can settle before a shot can begin.
                self._ready_still_frames = 0
                self._ready_striker_pos = None
                self._ready_positions_history = []
                self._ready_baseline_side = "unknown"
                return None

        # Striker was settled and now moved fast → shot is starting; lock in baseline side from READY position
        # Use the STABLE classifier (majority-vote over history) to get the most reliable baseline side.
        # Fall back to per-frame detection only if history is too short.
        locked_history = list(self._ready_positions_history)
        if locked_history:
            stable_side = classify_baseline_side_stable(locked_history, min_agreement=0.5)
        else:
            stable_side = self._ready_baseline_side
        # If stable classification fails but we have the striker position clearly, try single-frame
        if stable_side == "unknown" and self._ready_striker_pos is not None:
            stable_side = get_striker_baseline_side(self._ready_striker_pos)
        if stable_side == "unknown" and striker is not None and getattr(striker, "position", None) is not None:
            stable_side = get_striker_baseline_side(striker.position)
        locked_side = stable_side
        locked_pos = self._ready_striker_pos
        self._reset_cycle()
        self.state = ShotState.STRIKER_MOVING
        self._start_frame = frame_index
        self._start_timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._striker_id = striker.track_id
        self._last_striker_pos = striker.position
        self._start_striker_pos = locked_pos
        self._coin_ids_before = list(self._ready_coin_ids) or [c.track_id for c in coins]
        self._coin_start_positions = {c.track_id: c.position for c in coins if c.visible}
        for c in coins:
            self._coin_kinds[c.track_id] = c.kind
            self._last_coin_positions[c.track_id] = c.position
        self._max_striker_speed = striker.speed
        # Lock the baseline side for this shot (will not change mid-shot)
        self._shot_baseline_side = locked_side
        # Clear ready history for next shot
        self._ready_positions_history = []
        self._ready_baseline_side = "unknown"
        self._ready_still_frames = 0
        return None

    def _update_striker_moving(self, striker: Optional[Track], coins: List[Track], frame_index: int) -> Optional[ShotInfo]:
        striker_gone = striker is None or striker.track_id != self._striker_id or not striker.visible
        disp = 0.0
        if self._start_striker_pos and striker and striker.visible:
            disp = distance(self._start_striker_pos, striker.position)

        # Determine if this is a genuine shot (not just a placement adjustment or brief occlusion):
        # A real shot requires EITHER coins to have moved, significant striker displacement,
        # high striker speed, OR striker truly gone at speed (not just momentary hand occlusion at low speed).
        is_real_shot = (
            bool(self._moved_coins)                              # a coin was disturbed
            or disp >= 25.0                                      # striker travelled far from start
            or self._max_striker_speed >= 7.0                   # striker was flicked fast
            or (striker_gone and self._max_striker_speed >= 5.0) # striker gone only if it was moving quickly
        )

        if is_real_shot:
            self.state = ShotState.OBJECTS_MOVING
            self._still_frames = 0
            return self._update_objects_moving(striker, coins, frame_index)

        # Not a real shot yet. If striker has stopped (slow/stationary), cancel and return to READY.
        if not striker_gone and striker.speed < self.params.stop_threshold:
            self._still_frames += 1
        else:
            self._still_frames = 0

        if self._still_frames >= self.params.stop_frames:
            # Striker barely moved then stopped – treat as placement adjustment, not a shot.
            self.state = ShotState.READY
            self._reset_cycle()
            self._ready_striker_pos = None
            self._ready_still_frames = 0
            self._ready_baseline_side = "unknown"
        return None

    @staticmethod
    def _is_track_moving(track: Optional[Track], threshold: float) -> bool:
        """Return True if track exhibits real motion above `threshold`, filtering stationary jitter."""
        if track is None or not track.visible:
            return False
        if track.speed <= threshold:
            return False
        # When tracker position history is available, confirm the object is actually
        # translating rather than oscillating in place within a tiny Hough/camera jitter box.
        history = getattr(track, "history", None)
        if history is not None and len(history) >= 3 and track.speed < 8.0:
            recent = history[-3:]
            max_spread = max(
                distance(recent[i], recent[j])
                for i in range(len(recent))
                for j in range(i + 1, len(recent))
            )
            if max_spread <= 4.5:
                return False
        return True

    def _update_objects_moving(self, striker: Optional[Track], coins: List[Track], frame_index: int) -> Optional[ShotInfo]:
        for c in coins:
            if c.visible:
                self._last_coin_positions[c.track_id] = c.position
                self._coin_kinds[c.track_id] = c.kind
                # A coin is disturbed if its speed exceeds move_threshold or it moved > 10px from start
                start_p = self._coin_start_positions.get(c.track_id)
                if c.speed > self.params.move_threshold or (start_p and distance(c.position, start_p) > 10.0):
                    self._moved_coins.add(c.track_id)

        # --- MOTION CHECK: robustly check pieces actually in motion ---
        # 1. Striker: check any visible striker (survives track ID reassignment on bounce)
        striker_moving = self._is_track_moving(striker, self.params.stop_threshold)
        # 2. Coins that were disturbed during this shot
        shot_coins_moving = any(
            self._is_track_moving(c, self.params.stop_threshold)
            for c in coins
            if c.visible and c.track_id in self._moved_coins
        )
        # 3. Any secondary collision: genuine high-velocity movement on undisturbed coins
        fast_coin_moving = any(
            self._is_track_moving(c, 5.0)
            for c in coins
            if c.visible and c.track_id not in self._moved_coins
        )
        moving = striker_moving or shot_coins_moving or fast_coin_moving

        # Simple still-frame counter: thresholds (stop_threshold=2.6) already sit above
        # realistic centroid noise (≤2.3 px/f), so a hard-reset on motion is correct here.
        if moving:
            self._still_frames = 0
        else:
            self._still_frames += 1

        timed_out = frame_index - self._start_frame > self.params.max_shot_frames
        if self._still_frames >= self.params.stop_frames or timed_out:
            return self._finish(striker, coins, frame_index, "timeout" if timed_out else "complete")
        return None

    def _finish(self, striker: Optional[Track], coins: List[Track], frame_index: int, status: str) -> ShotInfo:
        visible_ids = {c.track_id for c in coins}
        striker_visible = bool(striker is not None and striker.visible)
        anomalies = ["timeout"] if status == "timeout" else []
        if self._start_striker_pos is None:
            anomalies.append("striker_start_unknown")
        if not striker_visible:
            if self._max_striker_speed < 2.5:
                anomalies.append("hand_occlusion")
            if getattr(self, "_frame_drop_detected", False):
                anomalies.append("frame_drop")

        lost_ids = sorted(set(self._coin_ids_before) - visible_ids)

        # Detect pocketed coins based on last known position near any pocket
        pockets = pocket_centers(BOARD_VIEW_SIZE)
        reach = pocket_radius(BOARD_VIEW_SIZE) * 2.5
        pocketed_coins: List[str] = []
        pocketed_details: List[Dict] = []
        for tid in lost_ids:
            last_pos = self._last_coin_positions.get(tid)
            if last_pos is not None:
                min_dist = min(distance(last_pos, p) for p in pockets)
                if min_dist <= reach:
                    raw_kind = self._coin_kinds.get(tid, "coin")
                    clean_kind = str(raw_kind).lower().replace("coin_", "")
                    pocketed_coins.append(clean_kind)
                    pocketed_details.append({
                        "track_id": tid,
                        "kind": clean_kind,
                        "last_pos": last_pos,
                        "pocket_distance": round(min_dist, 1),
                    })

        self.shot_count += 1
        completion_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        info = ShotInfo(
            shot_number=self.shot_count,
            status=status,
            start_frame=self._start_frame,
            end_frame=frame_index,
            striker_start=self._start_striker_pos,
            striker_end=self._last_striker_pos,
            striker_visible_at_end=striker_visible,
            max_striker_speed=round(self._max_striker_speed, 2),
            moved_coin_ids=sorted(self._moved_coins),
            lost_coin_ids=lost_ids,
            pocketed_coins=pocketed_coins,
            pocketed_coin_details=pocketed_details,
            coins_before=len(self._coin_ids_before),
            coins_after=len(coins),
            anomalies=anomalies,
            baseline_side=self._shot_baseline_side,
            start_timestamp=self._start_timestamp or completion_ts,
            completion_timestamp=completion_ts,
        )
        self.state = ShotState.READY
        self._reset_cycle()
        self._ready_striker_pos = None
        self._ready_coin_ids = []
        self._ready_still_frames = 0
        self._ready_baseline_side = "unknown"
        return info
