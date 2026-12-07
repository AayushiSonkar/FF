"""
tests/test_gate0_instrumentation.py

Gate 0 tests:
- Per-shot-attempt JSON trace & before/after snapshot creation without changing pipeline behaviour
- Offline replay runner (`scripts/replay.py`) on saved video & saved frame folder without a camera
- Ground-truth CSV comparison (`src/ground_truth.py` & `scripts/compare_ground_truth.py`)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.replay import run_offline_replay
from src.board.board_calibration import compute_calibration
from src.game_manager import create_game
from src.ground_truth import compare_files, compare_ledger_with_ground_truth, format_comparison_table, load_ground_truth_csv
from src.pipeline import FairStrikePipeline
from tests.conftest import make_board


def _build_synthetic_shot_frames():
    frames = []
    # Shot 1 (player1, black): pockets 1 black coin into top-left pocket
    for _ in range(4):
        frames.append(
            make_board(
                striker=(300, 520),
                coins=[("black", (160, 160)), ("black", (420, 160)), ("white", (420, 420))],
            )
        )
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
    return frames


def test_shot_trace_written_with_before_after_frames_and_all_fields(tmp_path):
    game = create_game(
        tmp_path,
        player1_id="p1",
        player1_name="Aarushi",
        player1_color="black",
        player2_id="p2",
        player2_name="Aayushi",
        player2_color="white",
        starting_player="player1",
    )
    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path)

    for fr in _build_synthetic_shot_frames():
        pipe.process_board_view(fr)

    trace_dir = tmp_path / game.game_id / "trace"
    shot_json = trace_dir / "shot_1.json"
    assert shot_json.exists()

    data = json.loads(shot_json.read_text(encoding="utf-8"))
    assert data["match_id"] == game.game_id
    assert data["shot_number"] == 1
    assert data["status"] == "completed"
    assert len(data["frame_ids"]) >= 4
    assert len(data["frames"]) == len(data["frame_ids"])
    assert len(data["shot_detector_states"]) == len(data["frame_ids"])

    first_frame = data["frames"][0]
    for key in ("frame_id", "board_visible", "striker_found", "coin_counts", "tracks", "shot_detector_state"):
        assert key in first_frame
    assert set(first_frame["coin_counts"].keys()) == {"black", "white", "queen"}

    assert data["rule_inputs"]["shot"]["shot_number"] == 1
    assert data["rule_outputs"]["final_result"] == "VALID"
    assert data["score_before"] == {"player1": 0, "player2": 0}
    assert data["score_after"] == {"player1": 1, "player2": 0}
    assert data["active_player_at_shot_start"]["turn"] == "player1"
    assert data["active_player_at_shot_end"]["turn"] == "player1"

    assert (tmp_path / data["before_frame_path"]).exists()
    assert (tmp_path / data["after_frame_path"]).exists()


def test_aborted_shot_attempt_on_invalid_board_also_writes_trace(tmp_path):
    game = create_game(tmp_path, player1_name="Aarushi", player2_name="Aayushi")
    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path)

    for _ in range(3):
        pipe.process_board_view(make_board(striker=(300, 520), coins=[("black", (200, 200))]))
    # Trigger motion
    pipe.process_board_view(make_board(striker=(260, 440), coins=[("black", (200, 200))]))
    # Board disappears mid-shot
    pipe.process_board_view(np.full((600, 600, 3), 240, dtype=np.uint8))

    trace_dir = tmp_path / game.game_id / "trace"
    traces = sorted(trace_dir.glob("*.json"))
    assert len(traces) == 1
    tr = json.loads(traces[0].read_text(encoding="utf-8"))
    assert tr["status"] == "aborted_invalid_board"
    assert tr["frames"][-1]["board_visible"] is False


def test_offline_replay_on_saved_video_and_folder(tmp_path):
    frames = _build_synthetic_shot_frames()

    # 1. Sequential images folder
    img_dir = tmp_path / "frames_seq"
    img_dir.mkdir()
    for idx, fr in enumerate(frames, start=1):
        cv2.imwrite(str(img_dir / f"frame_{idx:04d}.png"), fr)

    out_folder = tmp_path / "out_folder"
    rep_folder = run_offline_replay(img_dir, out_dir=out_folder, already_warped=True)
    assert rep_folder["total_frames"] == len(frames)
    assert rep_folder["shots_count"] == 1
    assert len(rep_folder["traces"]) == 1
    assert rep_folder["score_player1"] == 1

    # 2. Recorded AVI video file
    vid_path = tmp_path / "session.avi"
    wr = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (600, 600))
    for fr in frames:
        wr.write(fr)
    wr.release()

    out_vid = tmp_path / "out_vid"
    rep_vid = run_offline_replay(vid_path, out_dir=out_vid, already_warped=True)
    assert rep_vid["total_frames"] == len(frames)
    assert rep_vid["shots_count"] == 1
    assert len(rep_vid["traces"]) == 1


def test_ground_truth_csv_comparison_reports_exact_diffs(tmp_path):
    csv_path = tmp_path / "session_01.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "shot_no",
            "player_color",
            "expected_result",
            "own_coins_pocketed",
            "opponent_coins_pocketed",
            "queen_pocketed",
            "striker_pocketed",
            "notes",
        ])
        w.writerow([1, "black", "VALID", 1, 0, 0, 0, "Black potted own coin"])
        w.writerow([2, "white", "FOUL", 0, 0, 0, 1, "White striker pocketed"])
        w.writerow([3, "black", "VALID", 0, 0, 0, 0, "Clean miss"])

    game_json = tmp_path / "game.json"
    game_json.write_text(
        json.dumps({
            "game_id": "game_test",
            "player1_name": "Aarushi",
            "player1_color": "black",
            "player2_name": "Aayushi",
            "player2_color": "white",
            "shots": [
                {
                    "shot_number": 1,
                    "shot_owner": "player1",
                    "verdict": "VALID",
                    "pocketed_coin_colors": ["black"],
                    "rule_id": "",
                },
                {
                    "shot_number": 2,
                    "shot_owner": "player1",  # wrong player attributed
                    "verdict": "VALID",       # wrong verdict
                    "pocketed_coin_colors": [],
                    "rule_id": "",
                },
            ],
        }),
        encoding="utf-8",
    )

    report = compare_files(csv_path, game_json)
    assert report["expected_count"] == 3
    assert report["matched_count"] == 1
    assert report["rows"][0].matched is True
    assert report["rows"][1].matched is False
    assert "player_color(black!=white)" in report["rows"][1].mismatches
    assert "result(VALID!=FOUL)" in report["rows"][1].mismatches
    assert "striker_pocketed(False!=True)" in report["rows"][1].mismatches
    assert report["rows"][2].actual_result == "MISSING"

    table = format_comparison_table(report)
    assert "ExactMatches=1/3" in table


def test_session_01_ground_truth_csv_player_column_schema():
    csv_path = ROOT / "data" / "ground_truth" / "session_01.csv"
    assert csv_path.exists()
    rows = load_ground_truth_csv(csv_path)
    assert len(rows) >= 5
    assert rows[0].player_color == "player1"
    report = compare_ledger_with_ground_truth(
        rows[:2],
        {
            "game_id": "schema_check",
            "player1_color": "black",
            "player2_color": "white",
            "shots": [
                {"shot_number": 1, "shot_owner": "player1", "verdict": "VALID", "pocketed_coin_colors": ["black"]},
                {"shot_number": 2, "shot_owner": "player1", "verdict": "VALID", "pocketed_coin_colors": []},
            ],
        },
    )
    assert report["matched_count"] == 2
