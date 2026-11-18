"""
tests/test_final_audit_verification.py

Comprehensive 14-Scenario Verification Suite for FairStrike Audit & Repair:
T1: Board validation fails -> live_state=BOARD_NOT_DETECTED, no shot/foul recorded.
T2: Calibration missing -> live_state=BOARD_NOT_CALIBRATED, processing gated.
T3: Striker placed on Player 1 baseline -> live_state=WAITING_FOR_SHOT, side=player1.
T4: Striker placed on Player 2 baseline -> live_state=WAITING_FOR_SHOT, side=player2.
T5: Valid shot by P1 with no pocket -> 1 shot recorded for P1, score unchanged, turn switches to P2.
T6: Valid shot by P2 with no pocket -> 1 shot recorded for P2, score unchanged, turn switches to P1.
T7: P1 pockets own coin -> score_player1 increases, P1 retains turn.
T8: P1 commits foul (striker pocketed) -> score_player1 decreases (-1), foul recorded, evidence saved, turn switches to P2.
T9: Baseline unknown or striker missing at shot start -> marked as RESULT_NEEDS_REVIEW, no score deduction, no foul increment.
T10: Striker motion timeout -> illegal shot state foul (R003).
T11: End Match clicked -> match status=completed/finished, winner declared, finished_at recorded, Firestore updated.
T12: End Match with equal scores -> match status=completed/finished, winner='Draw / Tie'.
T13: Incomplete match (0 shots) -> match status=incomplete, no false winner, player stats unchanged.
T14: Completed match cannot record new shots.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest

from src.board.board_calibration import (
    BOARD_VIEW_SIZE,
    compute_calibration,
    get_striker_baseline_side,
)
from src.board.board_validator import validate_board_view
from src.camera.camera_manager import FrameStatus, CameraManager
from src.game_manager import (
    STATUS_ACTIVE,
    STATUS_COMPLETED,
    STATUS_FINISHED,
    STATUS_INCOMPLETE,
    create_game,
    finalize_and_close_match,
    load_game,
    save_game,
    utc_now_iso,
)
from src.pipeline import FairStrikePipeline, LiveUmpireState
from src.player_manager import calculate_player_stats, register_player
from src.rules.rule_engine import (
    RESULT_FOUL,
    RESULT_NEEDS_REVIEW,
    RESULT_VALID,
    RuleContext,
    RuleEngine,
)
from src.shot.shot_detector import ShotInfo
from src.turn_manager import TurnManager
from tests.conftest import make_board

IDENTITY_CORNERS = [[0, 0], [599, 0], [599, 599], [0, 599]]
STILL_FRAMES = 10


def line(start, end, steps):
    return [
        (start[0] + (end[0] - start[0]) * i / steps, start[1] + (end[1] - start[1]) * i / steps)
        for i in range(1, steps + 1)
    ]


def run_scene(pipeline, striker_path, coin_path, coin_still=None, still_striker_frames=4, settle=True):
    results = []
    first_striker = striker_path[0]
    extra = coin_still or []
    for _ in range(still_striker_frames):
        results.append(
            pipeline.process_board_view(
                make_board(coins=[("black", coin_path[0])] + extra, striker=first_striker)
            )
        )
    for striker, coin in zip(striker_path[1:], coin_path[1:]):
        results.append(
            pipeline.process_board_view(
                make_board(coins=[("black", coin)] + extra, striker=striker)
            )
        )
    last_striker, last_coin = striker_path[-1], coin_path[-1]
    for _ in range(STILL_FRAMES if settle else 0):
        results.append(
            pipeline.process_board_view(
                make_board(coins=[("black", last_coin)] + extra, striker=last_striker)
            )
        )
    return results


def make_test_fixture(tmp_path, monkeypatch):
    players_dir = tmp_path / "players"
    games_dir = tmp_path / "games"
    players_dir.mkdir(parents=True, exist_ok=True)
    games_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("src.player_manager.PLAYERS_DIR", players_dir)
    monkeypatch.setattr("src.config.GAMES_DIR", games_dir)

    p1 = register_player(name="Aarushi", password="Password123!", avatar="🎯", bio="P1")
    p2 = register_player(name="Aayushi", password="Password456!", avatar="⭐", bio="P2")

    game = create_game(
        games_dir=games_dir,
        player1_id=p1.player_id,
        player1_name=p1.name,
        player2_id=p2.player_id,
        player2_name=p2.name,
        player1_color="black",
        player2_color="white",
        starting_player="player1",
    )
    tm = TurnManager(
        player1_id=p1.player_id,
        player1_name=p1.name,
        player2_id=p2.player_id,
        player2_name=p2.name,
        starting_player="player1",
        player1_color="black",
        player2_color="white",
    )
    calib = compute_calibration(IDENTITY_CORNERS)
    pipeline = FairStrikePipeline(calib, game, games_dir=games_dir, turn_manager=tm)
    return p1, p2, game, tm, pipeline, games_dir


# =========================================================================
# T1: Board validation fails -> live_state=BOARD_NOT_DETECTED, no shot/foul
# =========================================================================
def test_t1_board_validation_fails_live_state_board_not_detected(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    blank_frame = np.zeros((600, 600, 3), dtype=np.uint8)
    res = pipeline.process_board_view(blank_frame)

    assert res.board_valid is False
    assert res.live_state == LiveUmpireState.BOARD_NOT_DETECTED
    assert "waiting for board" in res.live_message
    assert res.shot is None
    assert res.verdict is None
    assert len(game.shots) == 0
    assert len(game.fouls) == 0


# =========================================================================
# T2: Calibration missing -> live_state=BOARD_NOT_CALIBRATED, processing gated
# =========================================================================
def test_t2_calibration_missing_live_state_board_not_calibrated(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)
    pipeline.calibration = None

    raw_frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    res = pipeline.process_frame(raw_frame)

    assert res.board_valid is False
    assert res.live_state == LiveUmpireState.BOARD_NOT_CALIBRATED
    assert "calibration required" in res.live_message
    assert res.shot is None
    assert len(game.shots) == 0


# =========================================================================
# T3: Striker placed on Player 1 baseline -> live_state=WAITING_FOR_SHOT, side=player1
# =========================================================================
def test_t3_striker_placed_on_player1_baseline(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    board = make_board(coins=[("black", (450, 200))], striker=(300, 520))
    res = pipeline.process_board_view(board)

    assert res.board_valid is True
    assert res.striker is not None
    assert res.striker_baseline_side == "player1"
    assert res.live_state == LiveUmpireState.WAITING_FOR_SHOT
    assert "player1 baseline" in res.live_message


# =========================================================================
# T4: Striker placed on Player 2 baseline -> live_state=WAITING_FOR_SHOT, side=player2
# =========================================================================
def test_t4_striker_placed_on_player2_baseline(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    board = make_board(coins=[("black", (450, 200))], striker=(300, 80))
    res = pipeline.process_board_view(board)

    assert res.board_valid is True
    assert res.striker is not None
    assert res.striker_baseline_side == "player2"
    assert res.live_state == LiveUmpireState.WAITING_FOR_SHOT
    assert "player2 baseline" in res.live_message


# =========================================================================
# T5: Valid shot by P1 with no pocket -> 1 shot recorded for P1, score unchanged, switches to P2
# =========================================================================
def test_t5_valid_shot_by_p1_no_pocket_switches_to_p2(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    assert tm.current_turn == "player1"
    s_path = [(300, 520)] + line((300, 520), (300, 400), 8)
    c_path = [(450, 200)] * len(s_path)
    res = run_scene(pipeline, s_path, c_path)

    d = [r for r in res if r.shot is not None]
    assert len(d) == 1
    assert d[0].verdict.result == RESULT_VALID
    assert len(game.shots) == 1
    assert game.shots[0]["player"] == "player1"
    assert game.score_player1 == 0
    assert game.current_turn == "player2"
    assert tm.current_turn == "player2"


# =========================================================================
# T6: Valid shot by P2 with no pocket -> 1 shot recorded for P2, score unchanged, switches to P1
# =========================================================================
def test_t6_valid_shot_by_p2_no_pocket_switches_to_p1(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    # First switch turn to P2
    tm.switch_turn()
    game.current_turn = "player2"
    assert tm.current_turn == "player2"

    s_path = [(300, 80)] + line((300, 80), (300, 200), 8)
    c_path = [(450, 200)] * len(s_path)
    res = run_scene(pipeline, s_path, c_path)

    d = [r for r in res if r.shot is not None]
    assert len(d) == 1
    assert d[0].verdict.result == RESULT_VALID
    assert len(game.shots) == 1
    assert game.shots[0]["player"] == "player2"
    assert game.score_player2 == 0
    assert game.current_turn == "player1"
    assert tm.current_turn == "player1"


# =========================================================================
# T7: P1 pockets own coin -> score_player1 increases, P1 retains turn
# =========================================================================
def test_t7_p1_pockets_own_coin_score_increases_retains_turn(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    assert tm.current_turn == "player1"
    rec = tm.record_shot_outcome(shot_number=1, is_foul=False, pocketed_coins=["black"])
    game.score_player1 = tm.score_player1
    game.score_player2 = tm.score_player2
    game.current_turn = tm.current_turn

    assert rec.score_delta == 1
    assert game.score_player1 == 1
    assert game.score_player2 == 0
    assert rec.retained_turn is True
    assert game.current_turn == "player1"


# =========================================================================
# T8: P1 commits foul (striker pocketed) -> score_player1 decreases (-1), foul recorded, turn switches to P2
# =========================================================================
def test_t8_p1_commits_foul_striker_pocketed_penalty_and_turn_switch(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)
    game.score_player1 = 2
    tm.score_player1 = 2

    path = [(250, 520)] + line((250, 520), (55, 560), 12)
    res = run_scene(pipeline, path, [(450, 200)] * len(path), settle=False)
    for _ in range(STILL_FRAMES):
        res.append(pipeline.process_board_view(make_board(coins=[("black", (450, 200))])))

    done = [r for r in res if r.shot is not None]
    assert len(done) == 1
    assert done[0].verdict.is_foul is True
    assert done[0].verdict.primary_rule_id == "R001"
    assert len(game.fouls) == 1
    assert game.score_player1 == 1  # 2 - 1 = 1
    assert game.current_turn == "player2"
    assert done[0].evidence_path is not None
    assert done[0].evidence_path.is_file()


# =========================================================================
# T9: Baseline unknown at shot start -> marked as RESULT_NEEDS_REVIEW, no score deduction, no foul increment
# =========================================================================
def test_t9_baseline_unknown_at_shot_start_needs_review(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    shot = ShotInfo(
        shot_number=1,
        status="complete",
        start_frame=1,
        end_frame=15,
        striker_start=None,
        striker_end=None,
        striker_visible_at_end=True,
        max_striker_speed=0.0,
        baseline_side="unknown",
    )
    engine = RuleEngine()
    verdict = engine.evaluate(RuleContext(shot, BOARD_VIEW_SIZE))

    # Evaluate verdict through _record_shot
    verdict, evidence = pipeline._record_shot(
        make_board(), [], shot, verdict
    )

    assert verdict.result == RESULT_NEEDS_REVIEW
    assert verdict.is_foul is False
    assert verdict.is_needs_review is True
    assert game.score_player1 == 0
    assert len(game.fouls) == 0


# =========================================================================
# T10: Striker motion timeout -> illegal shot state foul
# =========================================================================
def test_t10_striker_motion_timeout_illegal_shot_state():
    engine = RuleEngine()
    shot = ShotInfo(
        shot_number=1,
        status="timeout",
        start_frame=1,
        end_frame=305,
        striker_start=(300, 520),
        striker_end=(300, 300),
        striker_visible_at_end=True,
        max_striker_speed=4.5,
        anomalies=["timeout"],
        baseline_side="player1",
    )
    verdict = engine.evaluate(RuleContext(shot, BOARD_VIEW_SIZE))
    assert verdict.is_foul is True
    assert verdict.primary_rule_id == "R003"


# =========================================================================
# T11: End Match clicked -> match status=completed/finished, winner declared, finished_at recorded, Firestore updated
# =========================================================================
def test_t11_end_match_winner_declared_firestore_updated(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    game.score_player1 = 3
    game.score_player2 = 1
    game.add_shot({"shot_number": 1, "player": "player1"})
    game.add_shot({"shot_number": 2, "player": "player2"})

    mock_firestore = MagicMock()
    mock_firestore.is_connected = True

    ok, msg = finalize_and_close_match(game, games_dir, firestore=mock_firestore)
    assert ok is True
    assert game.is_completed is True
    assert game.winner_name == "Aarushi"
    assert game.finished_at != ""
    assert mock_firestore.upload_game.called

    loaded = load_game(game.game_id, games_dir)
    assert loaded is not None
    assert loaded.is_completed is True
    assert loaded.winner_name == "Aarushi"


# =========================================================================
# T12: End Match with equal scores -> match status=completed/finished, winner='Draw / Tie'
# =========================================================================
def test_t12_end_match_equal_scores_draw(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    game.score_player1 = 2
    game.score_player2 = 2
    game.add_shot({"shot_number": 1, "player": "player1"})
    game.add_shot({"shot_number": 2, "player": "player2"})

    ok, msg = finalize_and_close_match(game, games_dir)
    assert ok is True
    assert game.is_completed is True
    assert game.winner_id == "tie"
    assert game.winner_name == "Draw / Tie"

    loaded = load_game(game.game_id, games_dir)
    assert loaded.winner_id == "tie"


# =========================================================================
# T13: Incomplete match (0 shots) -> match status=incomplete, no false winner, player stats unchanged
# =========================================================================
def test_t13_incomplete_match_zero_shots_player_stats_unchanged(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    # Match has 0 shots
    assert len(game.shots) == 0

    ok, msg = finalize_and_close_match(game, games_dir)
    assert ok is True
    assert game.status == STATUS_INCOMPLETE
    assert game.winner_name == "Match Incomplete (No Shots)"

    stats1 = calculate_player_stats(p1.player_id, games_dir=games_dir)
    assert stats1["matches_played"] == 0
    assert stats1["matches_won"] == 0


# =========================================================================
# T14: Completed match cannot record new shots
# =========================================================================
def test_t14_completed_match_cannot_record_new_shots(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    game.add_shot({"shot_number": 1, "player": "player1"})
    finalize_and_close_match(game, games_dir)
    assert game.is_completed is True

    shots_before = len(game.shots)
    # Attempt to record new shot on completed game
    game.add_shot({"shot_number": 2, "player": "player2"})
    assert len(game.shots) == shots_before

    fouls_before = len(game.fouls)
    # Attempt to record new foul on completed game
    game.add_foul({"foul_id": "f_99"})
    assert len(game.fouls) == fouls_before


# =========================================================================
# T15: Sequential alternating shots between Aarushi (P1) and Aayushi (P2)
#      Verifies:
#      - Settling required before shot flick (hand movement does NOT trigger shot)
#      - Shot 1 (Aarushi) recorded with full fields -> turn switches to Aayushi
#      - Shot 2 (Aayushi) recorded with full fields -> turn switches to Aarushi
#      - Shots 3 & 4 alternating
#      - Match finalized with 4 shots (2 for Aarushi, 2 for Aayushi)
# =========================================================================
def test_t15_sequential_alternating_players_with_hand_movement_and_full_shot_records(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = make_test_fixture(tmp_path, monkeypatch)

    # 1. Aarushi (Player 1) turn
    assert tm.current_turn == "player1"
    s_path1 = [(300, 520)] + line((300, 520), (300, 400), 8)
    c_path1 = [(450, 200)] * len(s_path1)
    res1 = run_scene(pipeline, s_path1, c_path1)
    d1 = [r for r in res1 if r.shot is not None]
    assert len(d1) == 1
    assert d1[0].verdict.result == RESULT_VALID
    assert len(game.shots) == 1
    shot1 = game.shots[0]
    assert shot1["shot_id"] == "shot_001"
    assert shot1["player"] == "player1"
    assert shot1["player_id"] == p1.player_id
    assert shot1["player_name"] == "Aarushi"
    assert shot1["start_timestamp"] != ""
    assert shot1["completion_timestamp"] != ""
    assert shot1["match_id"] == game.game_id
    assert tm.current_turn == "player2"
    assert game.current_turn == "player2"

    # 2. Hand movement across board without settling (moving striker between positions)
    # Fast motion across board with 0 settled frames
    hand_path = line((300, 300), (300, 100), 5)
    for pos in hand_path:
        pipeline.process_board_view(make_board(coins=[("black", (450, 200))], striker=pos))
    # Settle at new position for 8 frames
    for _ in range(STILL_FRAMES):
        pipeline.process_board_view(make_board(coins=[("black", (450, 200))], striker=(300, 80)))
    # Verify NO fake shot was triggered by hand movement!
    assert len(game.shots) == 1

    # 3. Aayushi (Player 2) valid shot from Player 2 baseline (y=80)
    s_path2 = [(300, 80)] + line((300, 80), (300, 200), 8)
    c_path2 = [(450, 200)] * len(s_path2)
    res2 = run_scene(pipeline, s_path2, c_path2)
    d2 = [r for r in res2 if r.shot is not None]
    assert len(d2) == 1
    assert d2[0].verdict.result == RESULT_VALID
    assert len(game.shots) == 2
    shot2 = game.shots[1]
    assert shot2["shot_id"] == "shot_002"
    assert shot2["player"] == "player2"
    assert shot2["player_id"] == p2.player_id
    assert shot2["player_name"] == "Aayushi"
    assert shot2["start_timestamp"] != ""
    assert shot2["completion_timestamp"] != ""
    assert tm.current_turn == "player1"
    assert game.current_turn == "player1"

    # 4. Shot 3: Aarushi (Player 1) plays again
    s_path3 = [(320, 520)] + line((320, 520), (320, 380), 8)
    c_path3 = [(450, 200)] * len(s_path3)
    res3 = run_scene(pipeline, s_path3, c_path3)
    d3 = [r for r in res3 if r.shot is not None]
    assert len(d3) == 1
    assert len(game.shots) == 3
    assert game.shots[2]["player"] == "player1"
    assert tm.current_turn == "player2"

    # 5. Shot 4: Aayushi (Player 2) plays again
    s_path4 = [(320, 80)] + line((320, 80), (320, 200), 8)
    c_path4 = [(450, 200)] * len(s_path4)
    res4 = run_scene(pipeline, s_path4, c_path4)
    d4 = [r for r in res4 if r.shot is not None]
    assert len(d4) == 1
    assert len(game.shots) == 4
    assert game.shots[3]["player"] == "player2"
    assert tm.current_turn == "player1"

    # Finalize match
    ok, msg = finalize_and_close_match(game, games_dir)
    assert ok is True
    assert game.is_completed is True
    assert len(game.shots) == 4

    # Check player stats: both players have exactly 2 shots each
    stats1 = calculate_player_stats(p1.player_id, games_dir=games_dir)
    stats2 = calculate_player_stats(p2.player_id, games_dir=games_dir)
    assert stats1["total_shots"] == 2
    assert stats2["total_shots"] == 2
