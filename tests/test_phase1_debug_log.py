"""
tests/test_phase1_debug_log.py

Phase 1 verification: per-frame JSONL debug logging and video replay script
record every required field accurately with zero pipeline behaviour change.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.replay_debug_log import replay_video_to_jsonl
from src.board.board_calibration import compute_calibration
from src.game_manager import create_game
from src.pipeline import FairStrikePipeline
from tests.conftest import make_board


REQUIRED_JSONL_KEYS = {
    "frame_number",
    "board_valid",
    "calibration_state",
    "fsm_state",
    "striker_detected",
    "striker_position",
    "coin_count_by_color",
    "tracked_ids",
    "max_speed",
    "pocket_candidates",
    "verdict",
    "score",
    "active_turn",
}


def test_per_frame_jsonl_debug_log_records_every_frame_and_video_replay(tmp_path):
    frames = []
    # Ready frames
    for _ in range(4):
        frames.append(
            make_board(
                striker=(300, 520),
                coins=[("black", (160, 160)), ("black", (420, 160)), ("white", (420, 420))],
            )
        )
    # Shot pocketing black coin near top-left pocket
    for sxy, cxy in [
        ((265, 445), (120, 120)),
        ((225, 365), (78, 78)),
        ((195, 305), (48, 48)),
        ((195, 305), None),
    ]:
        cl = ([("black", cxy)] if cxy else []) + [("black", (420, 160)), ("white", (420, 420))]
        frames.append(make_board(striker=sxy, coins=cl))
    for _ in range(6):
        frames.append(make_board(striker=(195, 305), coins=[("black", (420, 160)), ("white", (420, 420))]))
    # Include 1 invalid board frame at end
    frames.append(np.full((600, 600, 3), 245, dtype=np.uint8))

    vid_path = tmp_path / "phase1_test.avi"
    wr = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (600, 600))
    for fr in frames:
        wr.write(fr)
    wr.release()

    out_jsonl = tmp_path / "custom_debug.jsonl"
    rep = replay_video_to_jsonl(
        vid_path,
        jsonl_out=out_jsonl,
        games_dir=tmp_path / "games",
        already_warped=True,
    )

    assert out_jsonl.exists()
    rows = rep["rows"]
    assert len(rows) == len(frames)

    for row in rows:
        assert REQUIRED_JSONL_KEYS.issubset(row.keys())
        assert set(row["coin_count_by_color"].keys()) == {"black", "white", "queen"}
        assert set(row["score"].keys()) == {"player1", "player2"}

    # Check invalid-board row logged cleanly
    assert rows[-1]["board_valid"] is False
    assert rows[-1]["striker_detected"] is False

    # Check shot completion frame captured verdict + pocket candidate + updated score
    shot_rows = [r for r in rows if r["verdict"] is not None]
    assert len(shot_rows) == 1
    assert shot_rows[0]["verdict"] == "VALID"
    assert shot_rows[0]["score"] == {"player1": 1, "player2": 0}
    assert any(pc["source"] == "shot_pocketed" for pc in shot_rows[0]["pocket_candidates"])
