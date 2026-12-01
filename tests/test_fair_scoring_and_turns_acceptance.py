"""
tests/test_fair_scoring_and_turns_acceptance.py

Comprehensive regression suite for FairStrike's Custom Prototype Scoring Policy,
fair two-player turn management, evidence-based foul detection, fast shots,
corner-pocket false-detection guards, and idempotent Firestore consistency.

Covers all 13 mandatory acceptance scenarios + live game_121 / game_124 bug regressions.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.board.board_calibration import BOARD_VIEW_SIZE, compute_calibration
from src.firebase.firestore_manager import FirestoreManager
from src.game_manager import create_game, finalize_and_close_match, load_game
from src.objects.coin_detection import detect_coins
from src.objects.detection_common import KIND_COIN_BLACK, KIND_COIN_WHITE, KIND_QUEEN, KIND_STRIKER, Detection
from src.pipeline import FairStrikePipeline
from src.rules.rule_engine import RESULT_FOUL, RESULT_NEEDS_REVIEW, RESULT_VALID
from src.shot.shot_detector import ShotDetector, ShotParams, ShotState
from src.tracking.object_tracker import Track
from src.turn_manager import TurnManager
from tests.conftest import make_board
from tests.test_firestore_manager import MockFirestoreClient


def _make_match(tmp_path, starting="player1", require_queen_cover=True):
    mock_client = MockFirestoreClient()
    fm = FirestoreManager(client=mock_client)
    game = create_game(
        tmp_path,
        player1_id="aarushi", player1_name="Aarushi", player1_color="black",
        player2_id="aayushi", player2_name="Aayushi", player2_color="white",
        starting_player=starting,
    )
    game.require_queen_cover = require_queen_cover
    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path, firestore=fm)
    return game, pipe, fm, mock_client


def _play_shot(pipe: FairStrikePipeline, start_xy, flick_path, end_xy, coins_before, coins_during, coins_after):
    results = []
    for _ in range(4):
        results.append(pipe.process_board_view(make_board(striker=start_xy, coins=coins_before)))
    for i, sxy in enumerate(flick_path):
        c_list = coins_during[i] if i < len(coins_during) else coins_after
        results.append(pipe.process_board_view(make_board(striker=sxy, coins=c_list)))
    for _ in range(8):
        results.append(pipe.process_board_view(make_board(striker=end_xy, coins=coins_after)))
    done = [r for r in results if r.shot is not None]
    assert len(done) == 1, f"Expected 1 completed shot, got {len(done)}"
    return done[0]


# ---------------------------------------------------------------------------
# Scenarios 1-4: Independent scoring for both players (1 & 2 own coins)
# ---------------------------------------------------------------------------

def test_01_aarushi_pockets_one_black_coin(tmp_path):
    game, pipe, fm, store = _make_match(tmp_path, starting="player1")
    res = _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(260, 440), (210, 340), (160, 250)],
        end_xy=(160, 240),
        coins_before=[("black", (110, 110)), ("white", (420, 320))],
        coins_during=[
            [("black", (80, 80)), ("white", (420, 320))],
            [("black", (52, 52)), ("white", (420, 320))],
            [("white", (420, 320))],
        ],
        coins_after=[("white", (420, 320))],
    )
    assert res.shot.baseline_side == "player1"
    assert res.shot.pocketed_coins == ["black"]
    assert game.score_player1 == 1 and game.score_player2 == 0
    assert game.current_turn == "player1"
    assert game.shots[-1]["shooter_id"] == "aarushi"
    assert game.shots[-1]["firebase_sync_status"] == "synced"


def test_02_aayushi_pockets_one_white_coin(tmp_path):
    game, pipe, fm, store = _make_match(tmp_path, starting="player2")
    res = _play_shot(
        pipe,
        start_xy=(300, 80),
        flick_path=[(340, 150), (390, 230), (420, 290)],
        end_xy=(420, 300),
        coins_before=[("white", (485, 485)), ("black", (200, 300))],
        coins_during=[
            [("white", (520, 520)), ("black", (200, 300))],
            [("white", (548, 548)), ("black", (200, 300))],
            [("black", (200, 300))],
        ],
        coins_after=[("black", (200, 300))],
    )
    assert res.shot.baseline_side == "player2"
    assert res.shot.pocketed_coins == ["white"]
    assert game.score_player1 == 0 and game.score_player2 == 1
    assert game.current_turn == "player2"
    assert game.shots[-1]["shooter_id"] == "aayushi"


def test_03_aarushi_pockets_two_black_coins(tmp_path):
    game, pipe, _, _ = _make_match(tmp_path, starting="player1")
    res = _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(270, 440), (240, 360), (230, 300)],
        end_xy=(230, 290),
        coins_before=[("black", (120, 120)), ("black", (480, 120)), ("white", (300, 300))],
        coins_during=[
            [("black", (85, 85)), ("black", (515, 85)), ("white", (300, 300))],
            [("black", (55, 55)), ("black", (545, 55)), ("white", (300, 300))],
            [("white", (300, 300))],
        ],
        coins_after=[("white", (300, 300))],
    )
    assert res.shot.pocketed_coins == ["black", "black"]
    assert game.score_player1 == 2 and game.score_player2 == 0
    assert game.current_turn == "player1"


def test_04_aayushi_pockets_two_white_coins(tmp_path):
    game, pipe, _, _ = _make_match(tmp_path, starting="player2")
    res = _play_shot(
        pipe,
        start_xy=(300, 80),
        flick_path=[(300, 160), (300, 240), (300, 300)],
        end_xy=(300, 305),
        coins_before=[("white", (120, 480)), ("white", (480, 480)), ("black", (200, 250))],
        coins_during=[
            [("white", (85, 515)), ("white", (515, 515)), ("black", (200, 250))],
            [("white", (55, 545)), ("white", (545, 545)), ("black", (200, 250))],
            [("black", (200, 250))],
        ],
        coins_after=[("black", (200, 250))],
    )
    assert res.shot.pocketed_coins == ["white", "white"]
    assert game.score_player1 == 0 and game.score_player2 == 2
    assert game.current_turn == "player2"


# ---------------------------------------------------------------------------
# Scenarios 5 & 6: Opponent coin pocketed (no transfer) & clean miss
# ---------------------------------------------------------------------------

def test_05_opponent_coin_pocketed_no_score_transfer_and_switches_turn(tmp_path):
    game, pipe, _, _ = _make_match(tmp_path, starting="player1")
    # Aarushi (Black) pockets White coin -> NO point to Aayushi, turn switches to Aayushi
    res1 = _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(270, 440), (240, 360), (230, 300)],
        end_xy=(230, 290),
        coins_before=[("white", (110, 110)), ("black", (420, 320))],
        coins_during=[
            [("white", (80, 80)), ("black", (420, 320))],
            [("white", (52, 52)), ("black", (420, 320))],
            [("black", (420, 320))],
        ],
        coins_after=[("black", (420, 320))],
    )
    assert res1.shot.pocketed_coins == ["white"]
    assert game.score_player1 == 0 and game.score_player2 == 0
    assert game.shots[-1]["score_delta"] == 0
    assert game.current_turn == "player2"

    # Aayushi (White) pockets Black coin -> NO point to Aarushi, turn switches back to Aarushi
    res2 = _play_shot(
        pipe,
        start_xy=(300, 80),
        flick_path=[(330, 160), (360, 240), (370, 300), (370, 305)],
        end_xy=(370, 305),
        coins_before=[("black", (420, 320))],
        coins_during=[
            [("black", (465, 400))],
            [("black", (505, 480))],
            [("black", (545, 545))],
            [],
        ],
        coins_after=[],
    )
    assert res2.shot.pocketed_coins == ["black"]
    assert game.score_player1 == 0 and game.score_player2 == 0
    assert game.current_turn == "player1"


def test_06_clean_miss_switches_turn_without_scoring(tmp_path):
    game, pipe, _, _ = _make_match(tmp_path, starting="player1")
    res = _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(300, 450), (300, 370), (300, 310)],
        end_xy=(300, 305),
        coins_before=[("black", (450, 200))],
        coins_during=[[("black", (450, 200))]] * 3,
        coins_after=[("black", (450, 200))],
    )
    assert res.verdict.result == RESULT_VALID
    assert res.shot.pocketed_coins == []
    assert game.score_player1 == 0 and game.score_player2 == 0
    assert game.current_turn == "player2"


# ---------------------------------------------------------------------------
# Scenarios 7 & 8: Queen covered (+3) vs Queen uncovered (returned, 0 pts)
# ---------------------------------------------------------------------------

def test_07_queen_pocketed_and_covered_awards_three_plus_cover_coin(tmp_path):
    game, pipe, _, _ = _make_match(tmp_path, starting="player1", require_queen_cover=True)
    # Shot 1: Aarushi pockets Queen alone -> pending_cover, 0 points yet, retains turn
    _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(270, 440), (240, 360), (230, 300)],
        end_xy=(230, 295),
        coins_before=[("queen", (110, 110)), ("black", (460, 140))],
        coins_during=[
            [("queen", (80, 80)), ("black", (460, 140))],
            [("queen", (52, 52)), ("black", (460, 140))],
            [("black", (460, 140))],
        ],
        coins_after=[("black", (460, 140))],
    )
    assert game.score_player1 == 0
    assert game.queen_status == "pending_cover"
    assert game.queen_claimer == "player1"
    assert game.current_turn == "player1"

    # Shot 2: Aarushi pockets her own black coin -> Queen covered (+3 + 1 = +4)!
    _play_shot(
        pipe,
        start_xy=(350, 520),
        flick_path=[(370, 445), (400, 355), (430, 260)],
        end_xy=(430, 255),
        coins_before=[("black", (460, 140))],
        coins_during=[
            [("black", (505, 95))],
            [("black", (545, 55))],
            [],
        ],
        coins_after=[],
    )
    assert game.score_player1 == 4
    assert game.score_player2 == 0
    assert game.queen_status == "covered"
    assert game.current_turn == "player1"


def test_08_queen_not_covered_returned_zero_points_turn_switches(tmp_path):
    game, pipe, _, _ = _make_match(tmp_path, starting="player1", require_queen_cover=True)
    # Shot 1: Aarushi pockets Queen alone -> pending_cover
    _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(270, 440), (240, 360), (230, 300)],
        end_xy=(230, 295),
        coins_before=[("queen", (110, 110)), ("white", (460, 140))],
        coins_during=[
            [("queen", (80, 80)), ("white", (460, 140))],
            [("queen", (52, 52)), ("white", (460, 140))],
            [("white", (460, 140))],
        ],
        coins_after=[("white", (460, 140))],
    )
    assert game.queen_status == "pending_cover"
    assert game.score_player1 == 0

    # Shot 2: Aarushi pockets opponent's white coin (NOT own black coin) -> cover fails!
    _play_shot(
        pipe,
        start_xy=(350, 520),
        flick_path=[(370, 445), (400, 355), (430, 260)],
        end_xy=(430, 255),
        coins_before=[("white", (460, 140))],
        coins_during=[
            [("white", (505, 95))],
            [("white", (545, 55))],
            [],
        ],
        coins_after=[],
    )
    assert game.score_player1 == 0
    assert game.score_player2 == 0
    assert game.queen_status == "on_board"
    assert game.queen_claimer is None
    assert game.current_turn == "player2"


# ---------------------------------------------------------------------------
# Scenarios 9-13: Foul, hand occlusion, consecutive shots, fast shots, Firestore
# ---------------------------------------------------------------------------

def test_09_and_10_genuine_foul_vs_hand_occlusion(tmp_path):
    game, pipe, _, mock_client = _make_match(tmp_path, starting="player1")
    # Give Aarushi 2 points first
    game.score_player1 = 2
    pipe.turn_manager.score_player1 = 2

    # Scenario 9: Genuine striker pocket foul -> -1 penalty (score=1), foul=1, evidence saved, turn->player2
    results = []
    for _ in range(4):
        results.append(pipe.process_board_view(make_board(striker=(220, 520), coins=[("black", (300, 300))])))
    for sx, sy in [(155, 535), (105, 545), (58, 552)]:
        results.append(pipe.process_board_view(make_board(striker=(sx, sy), coins=[("black", (300, 300))])))
    for _ in range(8):
        results.append(pipe.process_board_view(make_board(striker=None, coins=[("black", (300, 300))])))

    foul_res = next(r for r in results if r.shot is not None)
    assert foul_res.verdict.result == RESULT_FOUL
    assert foul_res.verdict.primary_rule_id == "R001"
    assert game.score_player1 == 1
    assert len(game.fouls) == 1
    assert game.current_turn == "player2"
    assert f"fouls/{game.game_id}_foul_001" in mock_client.store

    # Scenario 10: Temporary hand occlusion at low speed (<2.5 px/f) -> NOT a foul
    det = ShotDetector(ShotParams(stop_frames=3))
    for f in range(1, 5):
        det.update([Track(1, "striker", (300.0, 80.0), f, velocity=(0.0, 0.0), hits=5)], f)
    det.update([Track(1, "striker", (300.0, 82.0), 5, velocity=(0.0, 1.5), hits=6)], 5)
    res_occ = None
    for f in range(6, 14):
        res_occ = det.update([Track(1, "striker", (300.0, 82.0), 5, velocity=(0.0, 0.0), hits=6, missed=f - 5)], f) or res_occ
    assert res_occ is None or ("hand_occlusion" in res_occ.anomalies and not pipe.rule_engine.evaluate(type("C", (), {"shot": res_occ, "board_size": 600})()).is_foul)


def test_11_12_13_consecutive_normal_and_fast_shots_with_idempotent_firebase(tmp_path):
    game, pipe, fm, mock_client = _make_match(tmp_path, starting="player1", require_queen_cover=True)

    # Shot 1: Aarushi fast shot pockets 1 black coin -> score 1:0, retains player1
    _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(265, 445), (215, 340), (160, 240)],
        end_xy=(160, 235),
        coins_before=[("black", (160, 160)), ("white", (430, 420))],
        coins_during=[
            [("black", (100, 100)), ("white", (430, 420))],
            [("black", (52, 52)), ("white", (430, 420))],
            [("white", (430, 420))],
        ],
        coins_after=[("white", (430, 420))],
    )
    assert game.score_player1 == 1 and game.current_turn == "player1"

    # Shot 2: Aarushi clean miss -> score stays 1:0, turn switches to Aayushi
    _play_shot(
        pipe,
        start_xy=(300, 520),
        flick_path=[(300, 440), (300, 360), (300, 300)],
        end_xy=(300, 295),
        coins_before=[("white", (430, 420))],
        coins_during=[[("white", (430, 420))]] * 3,
        coins_after=[("white", (430, 420))],
    )
    assert game.score_player1 == 1 and game.score_player2 == 0
    assert game.current_turn == "player2"

    # Shot 3: Aayushi fast shot pockets 1 white coin -> score 1:1, retains player2
    _play_shot(
        pipe,
        start_xy=(300, 80),
        flick_path=[(330, 150), (370, 235), (410, 320), (410, 325)],
        end_xy=(410, 325),
        coins_before=[("white", (430, 420))],
        coins_during=[
            [("white", (475, 465))],
            [("white", (515, 510))],
            [("white", (548, 548))],
            [],
        ],
        coins_after=[],
    )
    assert game.score_player1 == 1 and game.score_player2 == 1
    assert game.current_turn == "player2"

    # Verify idempotent Firebase sync & exact field parity
    assert len(game.shots) == 3
    shot_docs = [k for k in mock_client.store if k.startswith(f"games/{game.game_id}/shots/")]
    top_shot_docs = [k for k in mock_client.store if k.startswith(f"shots/{game.game_id}_")]
    assert len(shot_docs) == 3 and len(top_shot_docs) == 3

    # Re-uploading game must NOT create duplicate shot records
    fm.upload_game(game, sync_top_level=True)
    assert len([k for k in mock_client.store if k.startswith(f"games/{game.game_id}/shots/")]) == 3
    assert mock_client.store[f"matches/{game.game_id}"]["final_result"]["score_player1"] == 1
    assert mock_client.store[f"matches/{game.game_id}"]["final_result"]["score_player2"] == 1
    assert mock_client.store[f"shots/{game.game_id}_shot_003"]["shooter_id"] == "aayushi"
    assert mock_client.store[f"shots/{game.game_id}_shot_003"]["verdict"] == "VALID"

    # Reload from disk and verify parity
    reloaded = load_game(game.game_id, tmp_path)
    assert reloaded.score_player1 == 1 and reloaded.score_player2 == 1
    assert reloaded.current_turn == "player2"


# ---------------------------------------------------------------------------
# Regressions from live logs: game_121 / game_124 failure modes
# ---------------------------------------------------------------------------

def test_corner_pocket_green_bracket_not_misdetected_as_black_coin():
    """Reproduces evidence_shot017 corner hole (505, 505) wrapped in green bumper."""
    board = np.full((600, 600, 3), (170, 210, 235), dtype=np.uint8)
    # Green bracket surrounding a dark pocket hole at (505, 505)
    cv2.circle(board, (505, 505), 32, (40, 120, 40), -1)
    cv2.circle(board, (505, 505), 16, (18, 22, 18), -1)
    # One real black coin in center wood
    cv2.circle(board, (300, 250), 15, (30, 30, 30), -1)

    res = detect_coins(board)
    for c in res.coins:
        assert not (c.kind == KIND_COIN_BLACK and c.center[0] > 460 and c.center[1] > 460), (
            f"Empty corner pocket hole wrongly classified as black coin: {c}"
        )


def test_corner_flicker_not_in_before_and_no_inward_travel_rejected_as_pocket():
    """Corner shadow flickering during shot (not in _coin_ids_before, no inward motion) != pocket."""
    det = ShotDetector(ShotParams(stop_frames=3))
    for f in range(1, 5):
        det.update([Track(1, "striker", (300.0, 520.0), f, hits=5)], f)
    # Striker fires
    det.update([Track(1, "striker", (300.0, 440.0), 5, velocity=(0.0, -30.0), hits=6)], 5)
    # Phantom track 99 flickers inside corner pocket reach at (505, 505) for 1 frame then disappears
    det.update([
        Track(1, "striker", (300.0, 360.0), 6, velocity=(0.0, -15.0), hits=7),
        Track(99, "coin_black", (505.0, 505.0), 6, velocity=(0.0, 0.0), hits=1),
    ], 6)
    shot = None
    for f in range(7, 15):
        shot = det.update([Track(1, "striker", (300.0, 355.0), f, velocity=(0.0, 0.0), hits=8)], f) or shot

    assert shot is not None
    assert shot.pocketed_coins == []


def test_baseline_wiggle_under_18px_not_recorded_as_phantom_shot():
    """Small 5-12px placement wiggle with single-frame speed blip must NOT emit a shot."""
    det = ShotDetector(ShotParams(stop_frames=3))
    for f in range(1, 5):
        det.update([Track(1, "striker", (300.0, 520.0), f, hits=5)], f)
    # 1-frame speed blip 8.5 px/f with only 8px displacement
    det.update([Track(1, "striker", (308.0, 520.0), 5, velocity=(8.5, 0.0), hits=6)], 5)
    res = None
    for f in range(6, 15):
        res = det.update([Track(1, "striker", (308.0, 520.0), f, velocity=(0.0, 0.0), hits=7)], f) or res
    assert res is None and det.shot_count == 0


def test_stale_ready_history_does_not_assign_player2_to_center_shot():
    """Striker rests on P2 baseline then settles at board center (300, 260) -> baseline_side must be unknown."""
    det = ShotDetector(ShotParams(stop_frames=3))
    for f in range(1, 10):
        det.update([Track(1, "striker", (300.0, 90.0), f, hits=f)], f)
    # Striker dragged into center playing area (>30px shift clears stale P2 history)
    for i, f in enumerate(range(10, 14)):
        det.update([Track(1, "striker", (300.0, 260.0), f, hits=10 + i)], f)
    det.update([Track(1, "striker", (300.0, 310.0), 14, velocity=(0.0, 20.0), hits=14)], 14)
    shot = None
    for f in range(15, 25):
        shot = det.update([Track(1, "striker", (300.0, 330.0), f, velocity=(0.0, 0.0), hits=15)], f) or shot

    assert shot is not None
    assert shot.baseline_side == "unknown", f"Stale history leaked baseline_side='{shot.baseline_side}'"
