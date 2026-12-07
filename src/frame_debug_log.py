"""
src/frame_debug_log.py

Phase 1 purely-observational per-frame JSONL debug logger.
Logs one JSON object per processed frame without altering any detection,
tracking, shot FSM, rule, scoring, or turn behaviour.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.board.board_calibration import BOARD_VIEW_SIZE, pocket_centers, pocket_radius
from src.objects.detection_common import distance


def collect_pocket_candidates(
    tracks: Sequence[Any],
    board_size: int = BOARD_VIEW_SIZE,
    shot: Any = None,
) -> List[Dict[str, Any]]:
    """Observationally list visible coin tracks near pockets plus any completed-shot pockets."""
    pockets = pocket_centers(board_size)
    pr = pocket_radius(board_size)
    reach = pr * 2.5
    candidates: List[Dict[str, Any]] = []

    for t in tracks or []:
        if not getattr(t, "visible", False) or getattr(t, "group", "") != "coin":
            continue
        pos = getattr(t, "position", None)
        if pos is None:
            continue
        best_idx, _, best_d = min(
            ((i, p, distance(pos, p)) for i, p in enumerate(pockets)),
            key=lambda item: item[2],
        )
        if best_d <= reach:
            candidates.append({
                "source": "near_pocket_track",
                "track_id": int(getattr(t, "track_id", -1)),
                "kind": str(getattr(t, "kind", "")),
                "pocket_index": best_idx,
                "distance_px": round(float(best_d), 1),
                "speed": round(float(getattr(t, "speed", 0.0)), 2),
            })

    if shot is not None:
        for detail in getattr(shot, "pocketed_coin_details", []) or []:
            candidates.append({
                "source": "shot_pocketed",
                "track_id": detail.get("track_id"),
                "kind": detail.get("kind"),
                "pocket_index": detail.get("pocket_index"),
                "distance_px": detail.get("pocket_distance"),
                "evidence_type": detail.get("evidence_type"),
            })
    return candidates


class FrameDebugLogger:
    """Appends structured per-frame diagnostics to `<match_dir>/frame_debug.jsonl`."""

    def __init__(self, log_path: Path, shot_log_path: Optional[Path] = None) -> None:
        self.log_path = Path(log_path)
        self.shot_log_path = (
            Path(shot_log_path)
            if shot_log_path is not None
            else self.log_path.parent / "shot_debug.jsonl"
        )
        self._dir_ready = False

    def write_frame(
        self,
        *,
        frame_number: int,
        board_valid: bool,
        fsm_state: str,
        striker: Any,
        coins: Sequence[Any],
        tracks: Sequence[Any],
        pocket_candidates: List[Dict[str, Any]],
        verdict: Optional[str],
        score_p1: int,
        score_p2: int,
        active_turn: str,
        shot_owner: Optional[str],
        shot_number: Optional[int] = None,
        ui_state: str = "NO_SHOT",
        calibration_state: str = "OK",
    ) -> Dict[str, Any]:
        counts = {"black": 0, "white": 0, "queen": 0}
        for c in coins or []:
            k = str(getattr(c, "kind", "") or "").lower()
            if "black" in k:
                counts["black"] += 1
            elif "white" in k:
                counts["white"] += 1
            elif "queen" in k:
                counts["queen"] += 1

        visible_tracks = [t for t in (tracks or []) if getattr(t, "visible", False)]
        striker_ids = [int(t.track_id) for t in visible_tracks if getattr(t, "group", "") == "striker"]
        coin_ids = [int(t.track_id) for t in visible_tracks if getattr(t, "group", "") == "coin"]
        max_speed = round(max((float(getattr(t, "speed", 0.0)) for t in visible_tracks), default=0.0), 2)

        sc = getattr(striker, "center", None) if striker is not None else None
        record: Dict[str, Any] = {
            "frame_number": int(frame_number),
            "board_valid": bool(board_valid),
            "calibration_state": str(calibration_state),
            "fsm_state": str(fsm_state),
            "striker_detected": striker is not None,
            "striker_position": [round(float(sc[0]), 2), round(float(sc[1]), 2)] if sc is not None else None,
            "coin_count_by_color": counts,
            "tracked_ids": {
                "all": [int(t.track_id) for t in visible_tracks],
                "striker": striker_ids,
                "coins": coin_ids,
            },
            "max_speed": max_speed,
            "pocket_candidates": pocket_candidates,
            "verdict": verdict,
            "ui_state": ui_state,
            "shot_number": shot_number,
            "score": {"player1": int(score_p1), "player2": int(score_p2)},
            "active_turn": str(active_turn),
            "shot_owner": shot_owner,
        }

        if not self._dir_ready:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._dir_ready = True
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record

    def write_shot(
        self,
        *,
        frame_number: int,
        shot: Any,
        fsm_state: str,
        striker: Any,
        pocket_candidates: List[Dict[str, Any]],
        verdict: Optional[str],
        shot_owner: Optional[str],
        active_turn: str,
        score_p1: int,
        score_p2: int,
        score_delta: int = 0,
        calibration_state: str = "OK",
    ) -> Dict[str, Any]:
        """Append one per-shot JSONL diagnostic record to `shot_debug.jsonl`."""
        sc = getattr(striker, "center", None) if striker is not None else None
        s_start = getattr(shot, "striker_start", None)
        s_end = getattr(shot, "striker_end", None)
        record: Dict[str, Any] = {
            "frame_number": int(frame_number),
            "start_frame": int(getattr(shot, "start_frame", frame_number)),
            "end_frame": int(getattr(shot, "end_frame", frame_number)),
            "shot_number": int(getattr(shot, "shot_number", 0)),
            "fsm_state": str(fsm_state),
            "calibration_state": str(calibration_state),
            "striker_detected_at_frame": striker is not None,
            "striker_position": [round(float(sc[0]), 2), round(float(sc[1]), 2)] if sc is not None else None,
            "striker_start": [round(float(s_start[0]), 2), round(float(s_start[1]), 2)] if s_start is not None else None,
            "striker_end": [round(float(s_end[0]), 2), round(float(s_end[1]), 2)] if s_end is not None else None,
            "striker_visible_at_end": bool(getattr(shot, "striker_visible_at_end", False)),
            "baseline_side": str(getattr(shot, "baseline_side", "unknown")),
            "coin_counts_before_by_color": dict(getattr(shot, "coins_before_by_color", {}) or {}),
            "coin_counts_after_by_color": dict(getattr(shot, "coins_after_by_color", {}) or {}),
            "pocket_candidates": list(pocket_candidates or []),
            "pocketed_coins": list(getattr(shot, "pocketed_coins", []) or []),
            "verdict": verdict,
            "shot_owner": shot_owner,
            "active_turn": str(active_turn),
            "score_delta": int(score_delta),
            "scores": {"player1": int(score_p1), "player2": int(score_p2)},
        }
        if not self._dir_ready:
            self.shot_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._dir_ready = True
        with self.shot_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record
