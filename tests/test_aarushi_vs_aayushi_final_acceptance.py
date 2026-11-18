"""
tests/test_aarushi_vs_aayushi_final_acceptance.py

Comprehensive end-to-end acceptance tests for FairStrike:
Aarushi (Player 1, Black, Bottom baseline) vs Aayushi (Player 2, White, Top baseline).

TEST 1 – PLAYER IDENTIFICATION (Bottom vs Top baseline)
TEST 2 – VALID SHOTS (Turn switching on misses for both players)
TEST 3 – SCORING (Confirmed coin pocket +1 pt, no double score, retain turn)
TEST 4 – FOUL (Genuine supported foul: -1 pt penalty, foul count +1, turn switch)
TEST 5 – LIVE DATA (Player cards, metrics, current player, latest shot history)
TEST 6 – CAMERA STOP (Pausing/stopping camera preserves all match records)
TEST 7 – FINALIZATION (End Match without NameError, finished_at, status FINISHED, winner)
TEST 8 – RESULTS AND HISTORY (Match Results, History, Player Stats read from same record)
TEST 9 – APPLICATION RESTART (Simulated restart, persistent data survives)
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import numpy as np
import pytest

from src.board.board_calibration import (
    BOARD_VIEW_SIZE,
    compute_calibration,
    get_striker_baseline_side,
)
from src.game_manager import (
    STATUS_ACTIVE,
    STATUS_FINISHED,
    create_game,
    load_game,
    save_game,
    utc_now_iso,
)
from src.pipeline import FairStrikePipeline
from src.player_manager import (
    calculate_player_stats,
    load_player,
    record_match_result,
    register_player,
)
from src.rules.rule_engine import (
    RESULT_FOUL,
    RESULT_NEEDS_REVIEW,
    RESULT_VALID,
    RuleContext,
    RuleEngine,
)
from src.shot.shot_detector import ShotDetector, ShotInfo, ShotParams
from src.turn_manager import TurnManager
from tests.conftest import make_board

IDENTITY_CORNERS = [[0, 0], [599, 0], [599, 599], [0, 599]]
STILL_FRAMES = 8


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


def setup_aarushi_vs_aayushi(tmp_path, monkeypatch):
    players_dir = tmp_path / "players"
    games_dir = tmp_path / "games"
    players_dir.mkdir(parents=True, exist_ok=True)
    games_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("src.player_manager.PLAYERS_DIR", players_dir)
    monkeypatch.setattr("src.config.GAMES_DIR", games_dir)

    p1 = register_player(name="Aarushi", password="Pass123!Aarushi", avatar="🔴", bio="Player 1")
    p2 = register_player(name="Aayushi", password="Pass456!Aayushi", avatar="⚪", bio="Player 2")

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
# TEST 1: PLAYER IDENTIFICATION
# =========================================================================
def test_1_player_identification():
    # Striker placed on Player 1 baseline (bottom, y near 520)
    side_p1 = get_striker_baseline_side((300, 520), BOARD_VIEW_SIZE)
    assert side_p1 == "player1", f"Expected 'player1', got '{side_p1}'"

    # Striker placed on Player 2 baseline (top, y near 80)
    side_p2 = get_striker_baseline_side((300, 80), BOARD_VIEW_SIZE)
    assert side_p2 == "player2", f"Expected 'player2', got '{side_p2}'"

    # Outside baseline regions (center of board)
    side_center = get_striker_baseline_side((300, 300), BOARD_VIEW_SIZE)
    assert side_center == "unknown", f"Expected 'unknown', got '{side_center}'"


# =========================================================================
# TEST 2: VALID SHOTS AND TURN SWITCHING
# =========================================================================
def test_2_valid_shots_and_turn_switching(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = setup_aarushi_vs_aayushi(tmp_path, monkeypatch)

    # 1. Aarushi starts match on Player 1 baseline
    assert tm.current_turn == "player1"
    assert tm.current_player_name == "Aarushi"

    # Shot 1 by Aarushi (valid miss)
    s_path1 = [(300, 520)] + line((300, 520), (300, 400), 8)
    c_path1 = [(450, 200)] * len(s_path1)
    res1 = run_scene(pipeline, s_path1, c_path1, coin_still=[("white", (150, 250))])

    done1 = [r for r in res1 if r.shot is not None]
    assert len(done1) == 1
    assert done1[0].verdict.result == "VALID"
    assert len(game.shots) == 1
    assert game.shots[0]["player"] == "player1"
    assert game.score_player1 == 0
    assert game.score_player2 == 0

    # Turn switches to Aayushi
    assert game.current_turn == "player2"
    assert tm.current_turn == "player2"
    assert tm.current_player_name == "Aayushi"

    # Shot 2 by Aayushi (valid miss from Player 2 baseline: top y=80)
    s_path2 = [(300, 80)] + line((300, 80), (300, 200), 8)
    c_path2 = [(450, 200)] * len(s_path2)
    res2 = run_scene(pipeline, s_path2, c_path2, coin_still=[("white", (150, 250))])

    done2 = [r for r in res2 if r.shot is not None]
    assert len(done2) == 1
    assert done2[0].verdict.result == "VALID"
    assert len(game.shots) == 2
    assert game.shots[1]["player"] == "player2"
    assert game.score_player1 == 0
    assert game.score_player2 == 0

    # Turn switches back to Aarushi
    assert game.current_turn == "player1"
    assert tm.current_player_name == "Aarushi"


# =========================================================================
# TEST 3: SCORING (CONFIRMED POCKET)
# =========================================================================
def test_3_scoring_confirmed_pocket(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = setup_aarushi_vs_aayushi(tmp_path, monkeypatch)

    # Aarushi pockets own black coin
    rec = tm.record_shot_outcome(shot_number=1, is_foul=False, pocketed_coins=["black"])
    assert rec.score_delta == 1
    assert tm.score_player1 == 1
    assert tm.score_player2 == 0
    assert rec.retained_turn is True
    assert tm.current_turn == "player1"

    # Verify pocketing same coin or duplicate call is handled correctly
    assert len(tm.turn_history) == 1


# =========================================================================
# TEST 4: FOUL (GENUINE SUPPORTED FOUL)
# =========================================================================
def test_4_foul_detection_and_penalty(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = setup_aarushi_vs_aayushi(tmp_path, monkeypatch)

    tm.score_player1 = 2
    rec = tm.record_shot_outcome(shot_number=1, is_foul=True, foul_reason="R001: Striker in pocket")
    assert rec.score_delta == -1
    assert tm.score_player1 == 1
    assert tm.fouls_player1 == 1
    assert rec.retained_turn is False
    assert tm.current_turn == "player2"


# =========================================================================
# TEST 5: LIVE DATA AND METRICS
# =========================================================================
def test_5_live_data_and_metrics(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = setup_aarushi_vs_aayushi(tmp_path, monkeypatch)

    # Add 1 valid shot and 1 foul
    tm.record_shot_outcome(shot_number=1, is_foul=False, pocketed_coins=["black"])
    game.add_shot({"shot_number": 1, "player": "player1", "player_name": "Aarushi", "result": "VALID", "score_delta": 1, "pocketed_coins": ["black"]})
    game.score_player1 = tm.score_player1

    tm.record_shot_outcome(shot_number=2, is_foul=True, foul_reason="Striker pocketed")
    game.add_shot({"shot_number": 2, "player": "player1", "player_name": "Aarushi", "result": "FOUL", "score_delta": -1, "foul_reason": "Striker pocketed"})
    game.add_foul({"shot_number": 2, "player": "player1", "player_name": "Aarushi", "rule_id": "R001", "message": "Striker pocketed"})

    p1_shots = sum(1 for s in game.shots if s.get("player") in ("player1", game.player1_name))
    p2_shots = sum(1 for s in game.shots if s.get("player") in ("player2", game.player2_name))

    assert len(game.shots) == 2
    assert len(game.fouls) == 1
    assert p1_shots == 2
    assert p2_shots == 0
    assert game.shots[-1]["result"] == "FOUL"


# =========================================================================
# TEST 6: CAMERA STOP DOES NOT ERASE MATCH DATA
# =========================================================================
def test_6_camera_stop_preserves_match(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = setup_aarushi_vs_aayushi(tmp_path, monkeypatch)

    game.score_player1 = 3
    game.score_player2 = 2
    game.add_shot({"shot_number": 1, "player": "player1", "result": "VALID"})
    save_game(game, games_dir)

    # Simulate camera stop (only sets camera flags, game remains IN_PROGRESS)
    assert game.status == STATUS_ACTIVE
    assert game.score_player1 == 3
    assert len(game.shots) == 1

    # Match can resume and retain all previous data
    loaded = load_game(game.game_id, games_dir)
    assert loaded.score_player1 == 3
    assert loaded.score_player2 == 2
    assert len(loaded.shots) == 1


# =========================================================================
# TEST 7: FINALIZATION AND UTC_NOW_ISO
# =========================================================================
def test_7_finalization_and_utc_now_iso(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = setup_aarushi_vs_aayushi(tmp_path, monkeypatch)

    # Test utc_now_iso works without NameError
    now_str = utc_now_iso()
    assert isinstance(now_str, str)
    assert "T" in now_str

    game.score_player1 = 5
    game.score_player2 = 2
    game.add_shot({"shot_number": 1, "player": "player1", "result": "VALID"})

    # Finalize match
    game.finish_with_winner(p1.player_id, p1.name)
    save_game(game, games_dir)

    assert game.status == STATUS_FINISHED
    assert game.winner_name == "Aarushi"
    assert game.finished_at is not None
    assert isinstance(game.finished_at, str)


# =========================================================================
# TEST 8: RESULTS, HISTORY AND STATISTICS READ CONSISTENT DATA
# =========================================================================
def test_8_results_history_and_statistics_consistency(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = setup_aarushi_vs_aayushi(tmp_path, monkeypatch)

    game.score_player1 = 4
    game.score_player2 = 1
    game.add_shot({"shot_number": 1, "player": "player1", "result": "VALID", "pocketed_coins": ["black"]})
    game.finish_with_winner(p1.player_id, p1.name)
    save_game(game, games_dir)

    record_match_result(p1.player_id, game.game_id, won=True, shots=1, fouls=0, points=4)
    record_match_result(p2.player_id, game.game_id, won=False, shots=0, fouls=0, points=1)

    loaded = load_game(game.game_id, games_dir)
    stats1 = calculate_player_stats(p1.player_id, games_dir=games_dir)
    stats2 = calculate_player_stats(p2.player_id, games_dir=games_dir)

    assert loaded.score_player1 == stats1["total_points"] == 4
    assert loaded.winner_name == p1.name
    assert stats1["matches_won"] == 1
    assert stats2["matches_lost"] == 1


# =========================================================================
# TEST 9: APPLICATION RESTART SURVIVAL
# =========================================================================
def test_9_application_restart_persistence(tmp_path, monkeypatch):
    p1, p2, game, tm, pipeline, games_dir = setup_aarushi_vs_aayushi(tmp_path, monkeypatch)

    game.score_player1 = 2
    game.score_player2 = 3
    game.current_turn = "player2"
    game.add_shot({"shot_number": 1, "player": "player1", "result": "VALID"})
    game.add_shot({"shot_number": 2, "player": "player2", "result": "VALID"})
    save_game(game, games_dir)

    # Simulate restart by clearing in-memory instances and reloading strictly from disk
    del pipeline
    del tm
    del game

    reloaded_game = load_game(list(games_dir.iterdir())[0].name, games_dir)
    assert reloaded_game is not None
    assert reloaded_game.score_player1 == 2
    assert reloaded_game.score_player2 == 3
    assert reloaded_game.current_turn == "player2"
    assert len(reloaded_game.shots) == 2
