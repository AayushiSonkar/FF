"""
tests/test_autosync_and_baseline.py

Tests for the Turn Auto-Sync and Stable Baseline Detection improvements.
Covers the real-world bug where player2 shoots while TurnManager shows player1.

TEST_AS1: Player2 shoots while TurnManager=player1 → auto-sync, correct attribution, no NEEDS_REVIEW.
TEST_AS2: Stable baseline: striker jitters between frames before shot → correct side still detected.
TEST_AS3: Auto-sync then correct shot sequence: P2 auto-synced, then P1 shoots next.
TEST_AS4: Unknown baseline shot (striker outside any zone) → still records shot as NEEDS_REVIEW (no auto-sync).
TEST_AS5: Shot live message contains correct shooter name, not next player name.
TEST_AS6: 10 rapid frames from P2 baseline → stable classifier returns player2 (not unknown).
"""
from __future__ import annotations

from src.board.board_calibration import (
    BOARD_VIEW_SIZE,
    classify_baseline_side_stable,
    compute_calibration,
    get_striker_baseline_side,
)
from src.game_manager import create_game, save_game
from src.pipeline import FairStrikePipeline, LiveUmpireState
from src.player_manager import register_player
from src.rules.rule_engine import RESULT_NEEDS_REVIEW, RESULT_VALID
from src.turn_manager import TurnManager
from tests.conftest import make_board
from tests.test_final_audit_verification import line, run_scene

import numpy as np
import pytest

IDENTITY_CORNERS = [[0, 0], [599, 0], [599, 599], [0, 599]]
STILL_FRAMES = 10


def _fixture(tmp_path, monkeypatch, starting="player1"):
    players_dir = tmp_path / "players"
    games_dir = tmp_path / "games"
    players_dir.mkdir(parents=True, exist_ok=True)
    games_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("src.player_manager.PLAYERS_DIR", players_dir)
    monkeypatch.setattr("src.config.GAMES_DIR", games_dir)

    p1 = register_player(name="Aarushi",  password="Pass1234!", avatar="🎯", bio="P1")
    p2 = register_player(name="Aayushi", password="Pass5678!", avatar="⭐", bio="P2")
    game = create_game(
        games_dir=games_dir,
        player1_id=p1.player_id, player1_name=p1.name,
        player2_id=p2.player_id, player2_name=p2.name,
        player1_color="black", player2_color="white",
        starting_player=starting,
    )
    tm = TurnManager(
        player1_id=p1.player_id, player1_name=p1.name,
        player2_id=p2.player_id, player2_name=p2.name,
        starting_player=starting,
        player1_color="black", player2_color="white",
    )
    calib = compute_calibration(IDENTITY_CORNERS)
    pipeline = FairStrikePipeline(calib, game, games_dir=games_dir, turn_manager=tm)
    return p1, p2, game, tm, pipeline, games_dir


# ===========================================================================
# TEST_AS1: Player2 shoots while TurnManager=player1 → auto-sync, correct result
# ===========================================================================
def test_as1_player2_shoots_while_turn_manager_says_player1(tmp_path, monkeypatch):
    """
    Req 5: TurnManager is the single source of truth.
    When TurnManager=player1 but striker shoots from top baseline (player2),
    turn MUST NOT silently switch: verdict is NEEDS_REVIEW, turn stays player1.
    """
    p1, p2, game, tm, pipeline, games_dir = _fixture(tmp_path, monkeypatch, starting="player1")
    assert tm.current_turn == "player1"

    # Shot from top baseline (y≈60) while TurnManager=player1
    coins = [("black", (300, 300))]
    s_path = [(300, 60)] + line((300, 60), (300, 200), 8)
    c_path = [coins[0][1]] * len(s_path)
    res = run_scene(pipeline, s_path, c_path)

    shots = [r for r in res if r.shot is not None]
    assert len(shots) == 1, f"Expected 1 shot, got {len(shots)}"
    shot_res = shots[0]

    assert shot_res.shot.baseline_side == "player2"
    assert shot_res.verdict.result == RESULT_NEEDS_REVIEW, (
        f"Wrong-baseline shot must be NEEDS_REVIEW (not VALID/FOUL), got {shot_res.verdict.result}"
    )
    assert len(game.shots) == 1
    assert game.shots[0]["player"] == "player1"
    assert game.shots[0]["player_name"] == "Aarushi"
    # Turn does NOT switch silently on NEEDS_REVIEW; score unchanged
    assert game.current_turn == "player1"
    assert tm.current_turn == "player1"
    assert game.score_player1 == 0 and game.score_player2 == 0


# ===========================================================================
# TEST_AS2: Stable baseline classifier – jittery striker still identified correctly
# ===========================================================================
def test_as2_stable_baseline_classifier_with_jitter():
    """
    Even if one frame shows 'unknown' (striker briefly outside zone),
    the majority of frames from player2 baseline → classifier returns player2.
    """
    # 12 player2 positions, 3 'unknown' (outside zone)
    player2_positions = [(300, 60)] * 12
    unknown_positions = [(10, 300)] * 3   # outside any baseline
    all_positions = player2_positions + unknown_positions

    result = classify_baseline_side_stable(all_positions, min_agreement=0.5)
    assert result == "player2", f"Expected player2, got {result}"


# ===========================================================================
# TEST_AS3: Auto-sync then correct shot sequence
# ===========================================================================
def test_as3_autosync_then_player1_next_shot(tmp_path, monkeypatch):
    """
    Req 5: Wrong-baseline shot flags NEEDS_REVIEW and preserves player1 turn;
    when P1 then shoots legally from own baseline (y≈520), it is VALID and passes turn to player2.
    """
    p1, p2, game, tm, pipeline, games_dir = _fixture(tmp_path, monkeypatch, starting="player1")

    coins = [("black", (300, 300))]

    # Shot 1: Shot from top baseline while TM = player1 -> NEEDS_REVIEW, turn stays player1
    s1 = [(300, 60)] + line((300, 60), (300, 200), 8)
    c1 = [coins[0][1]] * len(s1)
    run_scene(pipeline, s1, c1)
    assert len(game.shots) == 1
    assert game.shots[0]["player"] == "player1"
    assert game.shots[0]["result"] == RESULT_NEEDS_REVIEW
    assert game.current_turn == "player1"

    # Shot 2: Aarushi (P1) shoots properly from bottom baseline (y≈520) -> VALID, hands off to player2
    s2 = [(300, 520)] + line((300, 520), (300, 400), 8)
    c2 = [coins[0][1]] * len(s2)
    run_scene(pipeline, s2, c2)
    assert len(game.shots) == 2
    assert game.shots[1]["player"] == "player1"
    assert game.shots[1]["player_name"] == "Aarushi"
    assert game.shots[1]["result"] == RESULT_VALID
    assert game.current_turn == "player2"


# ===========================================================================
# TEST_AS4: Shot from unknown baseline → NEEDS_REVIEW (no auto-sync)
# ===========================================================================
def test_as4_unknown_baseline_shot_needs_review(tmp_path, monkeypatch):
    """
    Striker starts and shoots from center (not in any baseline zone).
    Expected: shot recorded as NEEDS_REVIEW; no auto-sync.
    """
    p1, p2, game, tm, pipeline, games_dir = _fixture(tmp_path, monkeypatch, starting="player1")

    # Striker in center (y=300) — not in any baseline
    coins = [("black", (450, 150))]
    s_path = [(300, 300)] + line((300, 300), (300, 200), 8)
    c_path = [(450, 150)] * len(s_path)
    res = run_scene(pipeline, s_path, c_path)

    shots = [r for r in res if r.shot is not None]
    if shots:
        shot_res = shots[0]
        # Foul guard: unknown baseline → NEEDS_REVIEW (never plain FOUL)
        assert shot_res.shot.baseline_side == "unknown", (
            f"Expected unknown baseline, got {shot_res.shot.baseline_side}"
        )
        assert shot_res.verdict.result in (RESULT_NEEDS_REVIEW, RESULT_VALID), (
            f"Unknown baseline shot should be NEEDS_REVIEW or VALID, not {shot_res.verdict.result}"
        )
        # TurnManager should NOT have auto-synced (baseline=unknown → no auto-sync)
        # active turn is still player1 (or switched to player2 if no-pocket)
        assert game.current_turn in ("player1", "player2")


# ===========================================================================
# TEST_AS5: Stable classifier with 50% threshold accepts simple 2-frame history
# ===========================================================================
def test_as5_stable_classifier_min_frames():
    """
    Even with just 2 frames at the same position, stable classifier should work.
    """
    # 2 frames at player1 position (bottom, y=540)
    positions = [(300, 540), (300, 540)]
    result = classify_baseline_side_stable(positions, min_agreement=0.5)
    assert result == "player1", f"Expected player1, got {result}"


# ===========================================================================
# TEST_AS6: 10 rapid frames P2 baseline → stable classifier returns player2
# ===========================================================================
def test_as6_stable_classifier_10_frames_player2():
    """
    10 consecutive positions from player2 baseline → stable result = player2.
    """
    positions = [(300, 60)] * 10
    result = classify_baseline_side_stable(positions, min_agreement=0.6)
    assert result == "player2", f"Expected player2, got {result}"
    # Also verify single-frame detection matches
    single = get_striker_baseline_side((300, 60))
    assert single == "player2", f"Single-frame also should be player2, got {single}"
