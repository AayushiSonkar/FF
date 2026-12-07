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

import math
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
    max_shot_frames: int = 150    # maximum shot duration (~5-6s at 25-30fps) before forced completion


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
    locked_settled_frames: int = 0
    evidence_confidence: float = 1.0
    striker_end_velocity: Tuple[float, float] = (0.0, 0.0)
    striker_travel_px: float = 0.0
    coins_before_by_color: Dict[str, int] = field(default_factory=dict)
    coins_after_by_color: Dict[str, int] = field(default_factory=dict)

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
        self._ready_coin_positions: Dict[int, Point] = {}
        self._ready_coin_kinds: Dict[int, str] = {}
        self._ready_coin_counts_by_color: Dict[str, int] = {"black": 0, "white": 0, "queen": 0}
        self._ready_baseline_side: str = "unknown"
        self._ready_positions_history: List[Point] = []  # for stable classification
        self._ready_color_count_history: List[Dict[str, int]] = []
        self._ready_still_frames: int = 0
        self._start_timestamp: str = ""

    def _reset_cycle(self) -> None:
        self._start_frame = 0
        self._still_frames = 0
        self._motion_streak = 0
        self._moved_coins: set = set()
        self._max_striker_speed = 0.0
        self._max_striker_disp = 0.0
        self._pending_teleport_pos: Optional[Point] = None
        self._settle_color_count_history: List[Dict[str, int]] = []
        self._ready_settled_count = 0
        self._striker_id: Optional[int] = None
        self._start_striker_id: Optional[int] = None
        self._last_striker_pos: Optional[Point] = None
        self._last_striker_vel: Tuple[float, float] = (0.0, 0.0)
        self._start_striker_pos: Optional[Point] = None
        self._coin_ids_before: List[int] = []
        self._coin_counts_before_by_color: Dict[str, int] = {"black": 0, "white": 0, "queen": 0}
        self._coin_ids_seen: set = set()
        self._coin_seen_frames: Dict[int, int] = {}
        self._coin_kinds: Dict[int, str] = {}
        self._last_coin_positions: Dict[int, Point] = {}
        self._coin_velocities: Dict[int, Tuple[float, float]] = {}
        self._coin_first_seen: Dict[int, Tuple[int, Point]] = {}
        self._coin_last_seen_frame: Dict[int, int] = {}
        self._coin_start_positions: Dict[int, Point] = {}
        self._shot_baseline_side: str = "unknown"   # locked when shot starts
        self._frame_drop_detected: bool = False
        self._last_frame_index: Optional[int] = None

    def reset(self, *, reset_shot_count: bool = False) -> None:
        self.state = ShotState.READY
        if reset_shot_count:
            self.shot_count = 0
        self._reset_cycle()
        self._ready_striker_pos = None
        self._ready_coin_ids = []
        self._ready_coin_positions = {}
        self._ready_coin_kinds = {}
        self._ready_coin_counts_by_color = {"black": 0, "white": 0, "queen": 0}
        self._ready_color_count_history = []
        self._ready_baseline_side = "unknown"
        self._ready_positions_history = []
        self._ready_still_frames = 0
        self._start_timestamp = ""

    @staticmethod
    def _median_color_counts(history: Sequence[Dict[str, int]], fallback: Dict[str, int]) -> Dict[str, int]:
        if not history:
            return dict(fallback)
        out: Dict[str, int] = {}
        for color in ("black", "white", "queen"):
            vals = sorted(int(h.get(color, 0)) for h in history)
            out[color] = vals[len(vals) // 2]
        return out

    @staticmethod
    def _count_colors(tracks: Sequence[Track]) -> Dict[str, int]:
        counts = {"black": 0, "white": 0, "queen": 0}
        for c in tracks:
            k = str(getattr(c, "kind", "") or "").lower().replace("coin_", "")
            if k in counts:
                counts[k] += 1
        return counts

    @staticmethod
    def _pick_striker(tracks: Sequence[Track]) -> Optional[Track]:
        # Strictly require an actively visible striker detection; never revive invisible ghosts.
        visible_strikers = [t for t in tracks if t.group == "striker" and t.visible]
        if visible_strikers:
            return max(visible_strikers, key=lambda t: t.hits)
        return None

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
            step_jump = (
                distance(self._last_striker_pos, striker.position)
                if self._last_striker_pos is not None
                else 0.0
            )
            # Defer position/speed history update on >145px single-frame teleports inside STRIKER_MOVING
            if not (self.state == ShotState.STRIKER_MOVING and step_jump > 145.0):
                self._striker_id = striker.track_id
                self._last_striker_pos = striker.position
                if striker.speed >= 2.0:
                    self._last_striker_vel = getattr(striker, "velocity", (0.0, 0.0))
                self._max_striker_speed = max(self._max_striker_speed, striker.speed)
        for coin in visible_coins:
            self._coin_ids_seen.add(coin.track_id)
            self._coin_seen_frames[coin.track_id] = self._coin_seen_frames.get(coin.track_id, 0) + 1
            if coin.track_id not in self._coin_first_seen:
                self._coin_first_seen[coin.track_id] = (frame_index, coin.position)
            self._coin_last_seen_frame[coin.track_id] = frame_index
            self._coin_kinds[coin.track_id] = coin.kind
            self._last_coin_positions[coin.track_id] = coin.position
            if coin.speed >= 2.0:
                self._coin_velocities[coin.track_id] = coin.velocity
            start_p = self._coin_start_positions.get(coin.track_id)
            if self._is_track_moving(coin, self.params.move_threshold) or (
                start_p is not None and distance(coin.position, start_p) > 8.0
            ):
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
            # If striker shifted significantly (>30px) while READY (e.g. player picked up and placed
            # striker on their baseline), clear stale position votes from previous location.
            if self._ready_striker_pos is not None and distance(striker.position, self._ready_striker_pos) > 30.0:
                self._ready_positions_history = []
                self._ready_still_frames = 0
            self._ready_still_frames += 1
            self._ready_striker_pos = striker.position
            self._ready_coin_ids = [c.track_id for c in coins]
            self._ready_coin_positions = {c.track_id: c.position for c in coins}
            self._ready_coin_kinds = {c.track_id: c.kind for c in coins}
            cur_color_counts = self._count_colors(coins)
            self._ready_color_count_history.append(cur_color_counts)
            if len(self._ready_color_count_history) > 5:
                self._ready_color_count_history = self._ready_color_count_history[-5:]
            self._ready_coin_counts_by_color = self._median_color_counts(
                self._ready_color_count_history, cur_color_counts
            )
            # Track recent ready positions (5-frame window matches locked_pos median)
            self._ready_positions_history.append(striker.position)
            if len(self._ready_positions_history) > 5:
                self._ready_positions_history = self._ready_positions_history[-5:]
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
        if self._ready_still_frames < 3 or self._ready_striker_pos is None:
            return None

        # Guard against hand-carrying:
        # - Pickup from mid-board ("unknown" baseline) jumping > 90px is a hand carry.
        # - Jump from one baseline onto the opposite baseline (> 90px) is a turn handoff carry.
        # - Fast genuine flicks launched FROM a valid baseline into the playing field are allowed up to 150px.
        if striker is not None and striker.visible:
            jump = distance(self._ready_striker_pos, striker.position)
            dest_side = get_striker_baseline_side(striker.position)
            from_valid_baseline = self._ready_baseline_side in ("player1", "player2")
            cross_baseline_carry = (
                dest_side in ("player1", "player2")
                and dest_side != self._ready_baseline_side
            )
            allowed_jump = 150.0 if (from_valid_baseline and not cross_baseline_carry) else 90.0
            if jump > allowed_jump:
                # Tracker teleport or hand-carry: reset so new placement settles.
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
            recent_pts = locked_history[-5:]
            xs = sorted(p[0] for p in recent_pts)
            ys = sorted(p[1] for p in recent_pts)
            mid = len(recent_pts) // 2
            locked_pos = (xs[mid], ys[mid])
            stable_side = get_striker_baseline_side(locked_pos)
            if stable_side == "unknown":
                stable_side = classify_baseline_side_stable(recent_pts, min_agreement=0.6)
        else:
            locked_pos = self._ready_striker_pos
            stable_side = (
                get_striker_baseline_side(locked_pos)
                if locked_pos is not None
                else self._ready_baseline_side
            )
        locked_side = stable_side
        prev_settled_frames = self._ready_still_frames
        prev_ready_positions = dict(self._ready_coin_positions)
        prev_ready_kinds = dict(self._ready_coin_kinds)
        prev_ready_color_counts = dict(self._ready_coin_counts_by_color)
        self._reset_cycle()
        self.state = ShotState.STRIKER_MOVING
        self._ready_settled_count = prev_settled_frames
        self._start_frame = frame_index
        self._start_timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._striker_id = striker.track_id
        self._start_striker_id = striker.track_id
        self._last_striker_pos = striker.position
        self._last_striker_vel = getattr(striker, "velocity", (0.0, 0.0))
        self._start_striker_pos = locked_pos
        self._coin_ids_before = list(self._ready_coin_ids) or [c.track_id for c in coins]
        self._coin_counts_before_by_color = prev_ready_color_counts if self._ready_coin_ids else self._count_colors(coins)
        self._coin_ids_seen = set(self._coin_ids_before)
        # Preserve pre-shot ready positions for coins that may already jump/vanish on the launch frame
        for tid in self._coin_ids_before:
            self._coin_seen_frames[tid] = max(1, prev_settled_frames)
            if tid in prev_ready_positions:
                self._last_coin_positions[tid] = prev_ready_positions[tid]
                self._coin_first_seen[tid] = (frame_index - 1, prev_ready_positions[tid])
                self._coin_last_seen_frame[tid] = frame_index - 1
            if tid in prev_ready_kinds:
                self._coin_kinds[tid] = prev_ready_kinds[tid]
        self._coin_start_positions = {c.track_id: c.position for c in coins if c.visible}
        for c in coins:
            self._coin_ids_seen.add(c.track_id)
            self._coin_seen_frames[c.track_id] = self._coin_seen_frames.get(c.track_id, 0) + 1
            self._coin_kinds[c.track_id] = c.kind
            self._last_coin_positions[c.track_id] = c.position
            self._coin_first_seen[c.track_id] = (frame_index, c.position)
            self._coin_last_seen_frame[c.track_id] = frame_index
            if c.speed >= 2.0:
                self._coin_velocities[c.track_id] = c.velocity
        self._max_striker_speed = striker.speed
        self._max_striker_disp = distance(locked_pos, striker.position) if locked_pos is not None else 0.0
        # Lock the baseline side for this shot (will not change mid-shot)
        self._shot_baseline_side = locked_side
        # Clear ready history for next shot
        self._ready_positions_history = []
        self._ready_color_count_history = []
        self._ready_baseline_side = "unknown"
        self._ready_still_frames = 0
        return None

    def _update_striker_moving(self, striker: Optional[Track], coins: List[Track], frame_index: int) -> Optional[ShotInfo]:
        striker_gone = striker is None or striker.track_id != self._start_striker_id or not striker.visible
        disp = 0.0
        teleport_pending = False
        if self._start_striker_pos and striker and striker.visible:
            disp = distance(self._start_striker_pos, striker.position)
            step_jump = (
                distance(self._last_striker_pos, striker.position)
                if self._last_striker_pos is not None
                else 0.0
            )
            if self._pending_teleport_pos is not None:
                if disp < 35.0:
                    # Snapped back to start: single-frame detector teleport glitch
                    self._pending_teleport_pos = None
                    self._max_striker_disp = disp
                    self._last_striker_pos = striker.position
                else:
                    self._pending_teleport_pos = None
                    self._last_striker_pos = striker.position
                    self._max_striker_disp = max(self._max_striker_disp, disp)
            elif step_jump > 145.0:
                # Hold 1 frame before committing an extreme single-frame jump
                self._pending_teleport_pos = striker.position
                teleport_pending = True
            else:
                self._max_striker_disp = max(self._max_striker_disp, disp)

        # Cancel striker handoff / baseline pickup (e.g. P1 -> P2 turn transfer) before committing a shot
        if (
            striker is not None
            and striker.visible
            and self._start_striker_id is not None
            and striker.track_id != self._start_striker_id
            and self._max_striker_speed < 7.0
            and not any(
                c.speed > 5.0
                or (
                    c.track_id in self._coin_start_positions
                    and distance(c.position, self._coin_start_positions[c.track_id]) > 8.0
                )
                for c in coins
            )
        ):
            new_side = get_striker_baseline_side(striker.position)
            if new_side in ("player1", "player2") and new_side != self._shot_baseline_side:
                self.state = ShotState.READY
                self._reset_cycle()
                self._ready_striker_pos = striker.position
                self._ready_still_frames = 1
                self._ready_positions_history = [striker.position]
                self._ready_baseline_side = new_side
                return None

        # Determine if this is a genuine shot (not just a baseline adjustment, jitter, or brief occlusion):
        # A real shot requires meaningful displacement on preexisting coins OR substantial striker travel.
        real_coin_displaced = any(
            tid in self._moved_coins
            and tid in self._coin_start_positions
            and tid in self._last_coin_positions
            and distance(self._last_coin_positions[tid], self._coin_start_positions[tid]) > 10.0
            for tid in self._moved_coins
        )
        # Require substantial striker displacement (blocks 1-frame noisy jitter from inventing a shot):
        # Genuine flicks either move striker >= 28px, disturb coins while moving striker >= 16px,
        # or vanish rapidly into a pocket after moving >= 22px.
        is_real_shot = (
            (real_coin_displaced and self._max_striker_disp >= 16.0)
            or (not teleport_pending and self._max_striker_disp >= 28.0)
            or (striker_gone and self._max_striker_speed >= 6.0 and self._max_striker_disp >= 22.0)
        )

        # If a single-frame jitter jumped and snapped straight back to start with no coin motion,
        # clear transient displacement rather than committing on the snap-back frame.
        if (
            is_real_shot
            and not striker_gone
            and striker is not None
            and self._start_striker_pos is not None
            and not real_coin_displaced
            and distance(striker.position, self._start_striker_pos) < 18.0
        ):
            self._max_striker_disp = distance(striker.position, self._start_striker_pos)
            is_real_shot = False

        # Ignore horizontal adjustment slides that stay strictly inside the starting baseline without disturbing any coins
        if (
            is_real_shot
            and not striker_gone
            and striker is not None
            and not real_coin_displaced
            and self._shot_baseline_side in ("player1", "player2")
            and get_striker_baseline_side(striker.position) == self._shot_baseline_side
            and self._start_striker_pos is not None
            and abs(striker.position[1] - self._start_striker_pos[1]) < 20.0
            and self._max_striker_speed < 12.0
            and disp < 120.0
        ):
            is_real_shot = False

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
            net_disp = distance(recent[-1], recent[0])
            if max_spread <= 4.5 or net_disp <= 4.0:
                return False
        return True

    def _update_objects_moving(self, striker: Optional[Track], coins: List[Track], frame_index: int) -> Optional[ShotInfo]:
        for c in coins:
            if c.visible:
                self._last_coin_positions[c.track_id] = c.position
                self._coin_kinds[c.track_id] = c.kind
                # A coin is disturbed if it has real non-jitter motion or moved > 10px from start
                start_p = self._coin_start_positions.get(c.track_id)
                if self._is_track_moving(c, self.params.move_threshold) or (start_p and distance(c.position, start_p) > 10.0):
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
        high_motion = self._is_track_moving(striker, 5.5) or any(
            self._is_track_moving(c, 5.5) for c in coins if c.visible
        )

        if moving:
            self._motion_streak += 1
            # Ignore a 1-frame low-speed glitch once the board has mostly settled (>=2 still frames)
            if not (self._still_frames >= 2 and not high_motion and self._motion_streak < 2):
                self._still_frames = 0
                self._settle_color_count_history = []
        else:
            self._motion_streak = 0
            self._still_frames += 1
            self._settle_color_count_history.append(self._count_colors(coins))

        timed_out = frame_index - self._start_frame > self.params.max_shot_frames
        if self._still_frames >= self.params.stop_frames or timed_out:
            return self._finish(striker, coins, frame_index, "timeout" if timed_out else "complete")
        return None

    def _detect_pocketed_coins(
        self, candidate_ids: Sequence[int], visible_coins: Sequence[Track], frame_index: int = -1
    ) -> Tuple[List[str], List[Dict]]:
        """Evaluate vanished coin tracks against pocket proximity and fast-shot trajectory."""
        pockets = pocket_centers(BOARD_VIEW_SIZE)
        pr = pocket_radius(BOARD_VIEW_SIZE)
        reach = pr * 2.5
        pocketed_coins: List[str] = []
        pocketed_details: List[Dict] = []

        # Link fast-moving coin track handoffs (vanished at frame f, spawned same-kind at f+1..f+2 within 115px)
        # so fast shots (>45px/frame) neither lose velocity evidence nor double-count.
        handoff_parent_to_child: Dict[int, int] = {}
        implied_velocities: Dict[int, Tuple[float, float]] = {}
        handoff_pairs = []
        for parent_id in candidate_ids:
            p_pos = self._last_coin_positions.get(parent_id)
            p_frame = self._coin_last_seen_frame.get(parent_id, -1)
            p_kind = self._coin_kinds.get(parent_id, "")
            if p_pos is None or p_frame < 0:
                continue
            p_vel = self._coin_velocities.get(parent_id, (0.0, 0.0))
            p_pred = (p_pos[0] + p_vel[0], p_pos[1] + p_vel[1])
            for child_id, (c_frame, c_pos) in self._coin_first_seen.items():
                if child_id == parent_id or self._coin_kinds.get(child_id, "") != p_kind:
                    continue
                df = c_frame - p_frame
                if not (1 <= df <= 2):
                    continue
                d_link = min(distance(c_pos, p_pos), distance(c_pos, p_pred))
                if d_link <= 115.0 * df:
                    handoff_pairs.append((d_link, df, parent_id, child_id, p_pos, c_pos))
        handoff_pairs.sort()
        used_parents, used_children = set(), set()
        for _, df, parent_id, child_id, p_pos, c_pos in handoff_pairs:
            if parent_id in used_parents or child_id in used_children:
                continue
            used_parents.add(parent_id)
            used_children.add(child_id)
            handoff_parent_to_child[parent_id] = child_id
            implied_velocities[child_id] = ((c_pos[0] - p_pos[0]) / df, (c_pos[1] - p_pos[1]) / df)

        # Propagate preexisting identity strictly from coins that existed BEFORE the shot.
        # Transient corner detections chaining into other transient detections never become preexisting.
        preexisting_chain = set(self._coin_ids_before)
        changed = True
        while changed:
            changed = False
            for p_id, c_id in handoff_parent_to_child.items():
                if p_id in preexisting_chain and c_id not in preexisting_chain:
                    preexisting_chain.add(c_id)
                    changed = True

        seen_pocket_claims: List[Tuple[int, Point]] = []
        for tid in candidate_ids:
            if tid in handoff_parent_to_child:
                continue
            last_pos = self._last_coin_positions.get(tid)
            if last_pos is None:
                continue
            last_vel = self._coin_velocities.get(tid) or implied_velocities.get(tid, (0.0, 0.0))
            last_f = self._coin_last_seen_frame.get(tid, -1)
            # Require at least 2 consecutive missing frames before declaring pocketed
            if frame_index >= 0 and last_f >= 0 and (frame_index - last_f) < 2:
                continue

            # Skip if a non-vanished track also spawned right at this disappearance point
            pred_next = (last_pos[0] + last_vel[0], last_pos[1] + last_vel[1])
            handed_off_visible = any(
                other_id != tid
                and other_id not in used_children
                and 0 <= first_f - last_f <= 2
                and min(distance(first_pos, last_pos), distance(first_pos, pred_next)) <= 45.0
                for other_id, (first_f, first_pos) in self._coin_first_seen.items()
            )
            if handed_off_visible:
                continue

            # Skip if a currently visible coin occupies the exact disappearance point
            if any(c.visible and distance(last_pos, c.position) < 22.0 for c in visible_coins):
                continue

            nearest_idx, nearest_pocket, min_dist = min(
                ((i, p, distance(last_pos, p)) for i, p in enumerate(pockets)),
                key=lambda item: item[2],
            )

            first_info = self._coin_first_seen.get(tid)
            first_dist = distance(first_info[1], nearest_pocket) if first_info else min_dist
            start_pos = self._coin_start_positions.get(tid) or (first_info[1] if first_info else last_pos)
            inward_travel = distance(start_pos, nearest_pocket) - min_dist
            spd = math.hypot(last_vel[0], last_vel[1])
            seen_frames = self._coin_seen_frames.get(tid, 1)

            is_preexisting = tid in preexisting_chain
            if not is_preexisting:
                # Strictly require pre-shot detection before declaring a pocket (Req 4).
                continue

            evidence_type: Optional[str] = None
            eval_dist = min_dist
            to_px = nearest_pocket[0] - last_pos[0]
            to_py = nearest_pocket[1] - last_pos[1]
            vel_toward_pocket = (last_vel[0] * to_px + last_vel[1] * to_py) > 0.0
            moved_towards_pocket = (
                inward_travel >= 4.0
                or (spd >= 2.0 and vel_toward_pocket)
                or (tid in self._moved_coins and inward_travel >= 1.5)
            )
            if min_dist <= pr * 1.65 and (moved_towards_pocket or min_dist <= pr * 0.85):
                evidence_type = "near_pocket"
            elif min_dist <= pr * 2.05 and moved_towards_pocket:
                evidence_type = "near_pocket"
            elif spd >= 4.0 and min_dist <= pr * 4.5:
                proj_pts = [
                    (last_pos[0] + last_vel[0] * t, last_pos[1] + last_vel[1] * t)
                    for t in (0.5, 1.0, 1.5, 2.0, 2.5)
                ]
                best_proj = min(distance(pt, nearest_pocket) for pt in proj_pts)
                occupied_ahead = any(
                    c.visible and distance(pred_next, c.position) < 28.0 for c in visible_coins
                )
                if best_proj <= pr * 2.0 and not occupied_ahead:
                    evidence_type = "trajectory_into_pocket"
                    eval_dist = best_proj

            if evidence_type is not None:
                seen_pocket_claims.append((nearest_idx, last_pos))
                raw_kind = self._coin_kinds.get(tid, "coin")
                clean_kind = str(raw_kind).lower().replace("coin_", "")
                pocketed_coins.append(clean_kind)
                pocketed_details.append({
                    "track_id": tid,
                    "kind": clean_kind,
                    "last_pos": (round(float(last_pos[0]), 1), round(float(last_pos[1]), 1)),
                    "pocket_index": nearest_idx,
                    "pocket_center": nearest_pocket,
                    "pocket_distance": round(eval_dist, 1),
                    "velocity": (round(float(last_vel[0]), 1), round(float(last_vel[1]), 1)),
                    "inward_travel_px": round(float(inward_travel), 1),
                    "preexisting": is_preexisting,
                    "evidence_type": evidence_type,
                })

        return pocketed_coins, pocketed_details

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
        candidate_pocket_ids = sorted((set(self._coin_ids_before) | self._coin_ids_seen) - visible_ids)
        pocketed_coins, pocketed_details = self._detect_pocketed_coins(
            candidate_pocket_ids, coins, frame_index=frame_index
        )
        settled_after_by_color = self._median_color_counts(
            self._settle_color_count_history, self._count_colors(coins)
        )
        # Cross-check settled per-color coin counts before vs after shot to suppress duplicate pocket artifacts
        if sum(self._coin_counts_before_by_color.values()) > 0 and pocketed_coins:
            allowed_drops = {
                c: max(0, self._coin_counts_before_by_color.get(c, 0) - settled_after_by_color.get(c, 0))
                for c in ("black", "white", "queen")
            }
            filtered_coins: List[str] = []
            filtered_details: List[Dict] = []
            used_per_color = {"black": 0, "white": 0, "queen": 0}
            for kind_str, detail in zip(pocketed_coins, pocketed_details):
                if kind_str in used_per_color:
                    if used_per_color[kind_str] < allowed_drops.get(kind_str, 0):
                        used_per_color[kind_str] += 1
                        filtered_coins.append(kind_str)
                        filtered_details.append(detail)
                else:
                    filtered_coins.append(kind_str)
                    filtered_details.append(detail)
            pocketed_coins = filtered_coins
            pocketed_details = filtered_details

        self.shot_count += 1
        completion_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ev_conf = 1.0
        if anomalies:
            ev_conf -= 0.25 * len(anomalies)
        if not striker_visible:
            ev_conf -= 0.1
        ev_conf = round(max(0.1, min(1.0, ev_conf)), 2)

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
            locked_settled_frames=self._ready_settled_count,
            evidence_confidence=ev_conf,
            striker_end_velocity=(
                round(float(self._last_striker_vel[0]), 2),
                round(float(self._last_striker_vel[1]), 2),
            ),
            striker_travel_px=round(float(self._max_striker_disp), 1),
            coins_before_by_color=dict(self._coin_counts_before_by_color),
            coins_after_by_color=settled_after_by_color,
        )
        self.state = ShotState.READY
        self._reset_cycle()
        self._ready_striker_pos = None
        self._ready_coin_ids = []
        self._ready_coin_positions = {}
        self._ready_coin_kinds = {}
        self._ready_coin_counts_by_color = {"black": 0, "white": 0, "queen": 0}
        self._ready_color_count_history = []
        self._ready_still_frames = 0
        self._ready_baseline_side = "unknown"
        return info
