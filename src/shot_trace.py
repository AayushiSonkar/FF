"""
src/shot_trace.py

Gate 0 purely-observational shot attempt tracer.
Writes per-attempt trace JSON files (`data/games/<match_id>/trace/shot_<n>.json`)
alongside before/after board snapshots without modifying detection, tracking,
rule, scoring, or turn behaviour.
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import cv2
import numpy as np


def _coin_counts_by_colour(coins: List[Any]) -> Dict[str, int]:
    counts = {"black": 0, "white": 0, "queen": 0}
    for c in coins or []:
        kind = str(getattr(c, "kind", "") or "").lower()
        if "black" in kind:
            counts["black"] += 1
        elif "white" in kind:
            counts["white"] += 1
        elif "queen" in kind:
            counts["queen"] += 1
    return counts


def _serialize_tracks(tracks: List[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for t in tracks or []:
        pos = getattr(t, "position", None)
        vel = getattr(t, "velocity", (0.0, 0.0))
        out.append({
            "track_id": int(getattr(t, "track_id", -1)),
            "group": str(getattr(t, "group", "")),
            "kind": str(getattr(t, "kind", "")),
            "position": [round(float(pos[0]), 2), round(float(pos[1]), 2)] if pos is not None else None,
            "velocity": [round(float(vel[0]), 2), round(float(vel[1]), 2)] if vel is not None else [0.0, 0.0],
            "speed": round(float(getattr(t, "speed", 0.0)), 2),
            "visible": bool(getattr(t, "visible", False)),
            "age": int(getattr(t, "age", 0)),
            "missed_frames": int(getattr(t, "missed_frames", 0)),
        })
    return out


class ShotTraceCollector:
    """Collects frame-by-frame telemetry per shot attempt and writes trace artifacts."""

    def __init__(self, games_dir: Path, game_id: str, pre_buffer_size: int = 5) -> None:
        self.games_dir = Path(games_dir)
        self.game_id = str(game_id)
        self._pre_buffer: Deque[Dict[str, Any]] = deque(maxlen=max(1, pre_buffer_size))
        self._attempt_counter = 0
        self._active: Optional[Dict[str, Any]] = None

    @property
    def trace_dir(self) -> Path:
        return self.games_dir / self.game_id / "trace"

    def build_frame_snapshot(
        self,
        *,
        frame_id: int,
        board_visible: bool,
        striker: Any,
        coins: List[Any],
        tracks: List[Any],
        shot_detector_state: str,
    ) -> Dict[str, Any]:
        sc = getattr(striker, "center", None) if striker is not None else None
        return {
            "frame_id": int(frame_id),
            "board_visible": bool(board_visible),
            "striker_found": striker is not None,
            "striker_pos": [round(float(sc[0]), 2), round(float(sc[1]), 2)] if sc is not None else None,
            "striker_confidence": round(float(getattr(striker, "confidence", 0.0)), 3) if striker is not None else 0.0,
            "coin_counts": _coin_counts_by_colour(coins),
            "tracks": _serialize_tracks(tracks),
            "shot_detector_state": str(shot_detector_state),
        }

    def record_ready_frame(self, snap: Dict[str, Any], board: Optional[np.ndarray]) -> None:
        self._pre_buffer.append({
            "snapshot": snap,
            "board": board.copy() if isinstance(board, np.ndarray) and board.size > 0 else None,
        })

    def start_attempt(
        self,
        *,
        attempt_hint: int,
        start_snap: Dict[str, Any],
        before_board: Optional[np.ndarray],
        score_before: Dict[str, int],
        active_player_start: Dict[str, Any],
    ) -> None:
        self._attempt_counter = max(self._attempt_counter + 1, int(attempt_hint))
        pre_snaps = [item["snapshot"] for item in self._pre_buffer]
        frames = pre_snaps + [start_snap]
        chosen_before = before_board
        if chosen_before is None and self._pre_buffer:
            chosen_before = self._pre_buffer[-1]["board"]
        self._active = {
            "attempt_number": self._attempt_counter,
            "match_id": self.game_id,
            "pre_ready_frame_ids": [f["frame_id"] for f in pre_snaps],
            "frames": frames,
            "before_board": chosen_before.copy() if isinstance(chosen_before, np.ndarray) and chosen_before.size > 0 else None,
            "score_before": dict(score_before),
            "active_player_at_shot_start": dict(active_player_start),
        }

    def append_frame(self, snap: Dict[str, Any]) -> None:
        if self._active is None:
            return
        frames = self._active["frames"]
        if not frames or frames[-1]["frame_id"] != snap["frame_id"]:
            frames.append(snap)

    @property
    def has_active_attempt(self) -> bool:
        return self._active is not None

    def finalize_attempt(
        self,
        *,
        shot_number: Optional[int],
        status: str,
        after_board: Optional[np.ndarray],
        rule_inputs: Optional[Dict[str, Any]],
        rule_outputs: Optional[Dict[str, Any]],
        score_after: Dict[str, int],
        active_player_end: Dict[str, Any],
    ) -> Optional[Path]:
        if self._active is None:
            return None

        attempt = self._active
        self._active = None

        trace_num = int(shot_number) if shot_number is not None else int(attempt["attempt_number"])
        self.trace_dir.mkdir(parents=True, exist_ok=True)

        before_rel = ""
        after_rel = ""
        before_img = attempt.get("before_board")
        if isinstance(before_img, np.ndarray) and before_img.size > 0:
            before_path = self.trace_dir / f"shot_{trace_num}_before.jpg"
            cv2.imwrite(str(before_path), before_img)
            try:
                before_rel = before_path.relative_to(self.games_dir).as_posix()
            except ValueError:
                before_rel = before_path.name

        if isinstance(after_board, np.ndarray) and after_board.size > 0:
            after_path = self.trace_dir / f"shot_{trace_num}_after.jpg"
            cv2.imwrite(str(after_path), after_board)
            try:
                after_rel = after_path.relative_to(self.games_dir).as_posix()
            except ValueError:
                after_rel = after_path.name

        frames = attempt["frames"]
        payload = {
            "match_id": self.game_id,
            "attempt_number": int(attempt["attempt_number"]),
            "shot_number": shot_number,
            "status": status,
            "frame_ids": [f["frame_id"] for f in frames],
            "pre_ready_frame_ids": attempt["pre_ready_frame_ids"],
            "shot_detector_states": [f["shot_detector_state"] for f in frames],
            "frames": frames,
            "rule_inputs": rule_inputs or {},
            "rule_outputs": rule_outputs or {},
            "score_before": attempt["score_before"],
            "score_after": dict(score_after),
            "active_player_at_shot_start": attempt["active_player_at_shot_start"],
            "active_player_at_shot_end": dict(active_player_end),
            "before_frame_path": before_rel,
            "after_frame_path": after_rel,
        }

        out_path = self.trace_dir / f"shot_{trace_num}.json"
        if out_path.exists() and shot_number is None:
            out_path = self.trace_dir / f"attempt_{attempt['attempt_number']}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path
