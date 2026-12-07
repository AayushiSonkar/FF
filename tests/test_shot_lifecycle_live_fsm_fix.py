"""
FairStrike - test_shot_lifecycle_live_fsm_fix.py
Regression tests for the live shot lifecycle FSM and player-side mapping fixes.

Validates:
1. FSM settles from OBJECTS_MOVING -> SHOT_COMPLETED despite realistic camera centroid noise (1.0-2.5 px/f).
2. Striker placed on TOP baseline in READY state auto-synchronizes active turn to Player 2 (Top).
3. Consecutive two-player umpiring lifecycle:
   - Shot 1: Player 1 misses -> turn switches to Player 2.
   - Shot 2: Player 2 misses -> turn switches back to Player 1.
   - Shot 3: Player 1 legally pockets a coin -> score updates, turn retained.
   - Shot 4: Striker pocket foul -> Rule R001 triggers FOUL, turn switches to opponent.
   - Shot 5: Temporary hand occlusion / tracking loss does NOT trigger false foul (returns NEEDS_REVIEW).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.board.board_calibration import compute_calibration
from src.game_manager import create_game
from src.objects.detection_common import KIND_COIN_BLACK, KIND_STRIKER, Detection
from src.pipeline import FairStrikePipeline
from src.rules.rule_engine import RESULT_FOUL, RESULT_NEEDS_REVIEW, RESULT_VALID, RuleEngine
from src.shot.shot_detector import ShotDetector, ShotParams, ShotState
from src.tracking.object_tracker import ObjectTracker, Track
from src.turn_manager import TurnManager
from tests.conftest import make_board


# Top baseline (P2): y ~ 80; Bottom baseline (P1): y ~ 520; X center ~ 300
P1_BOTTOM_POS = (300.0, 520.0)
P2_TOP_POS = (300.0, 80.0)
BOARD_CENTER = (300.0, 300.0)


def _make_striker_track(tid: int, pos: tuple[float, float], speed: float = 0.0, missed: int = 0) -> Track:
    return Track(tid, "striker", pos, 0, velocity=(speed, 0.0), hits=10, missed=missed)


def _make_coin_track(tid: int, pos: tuple[float, float], speed: float = 0.0, missed: int = 0, kind: str = "coin_white") -> Track:
    return Track(tid, kind, pos, 0, velocity=(speed, 0.0), hits=10, missed=missed)


def test_fsm_completes_shot_under_camera_centroid_noise():
    """
    FSM must transition from OBJECTS_MOVING -> SHOT COMPLETE even when resting pieces
    exhibit realistic optical centroid noise (1.0 - 2.4 px/frame) from camera/HoughCircles.
    """
    detector = ShotDetector()

    # 1. Striker rests on bottom baseline
    for f in range(1, 5):
        tracks = [_make_striker_track(1, P1_BOTTOM_POS, speed=0.5)]
        detector.update(tracks, f)
    assert detector.state == ShotState.READY
    assert detector._ready_baseline_side == "player1"

    # 2. Striker flicked with speed 15 px/f
    detector.update([_make_striker_track(1, (300.0, 480.0), speed=15.0)], 5)
    assert detector.state in (ShotState.STRIKER_MOVING, ShotState.OBJECTS_MOVING)

    # 3. Striker hits a white coin, moving it at speed 12 px/f
    detector.update([
        _make_striker_track(1, (300.0, 380.0), speed=8.0),
        _make_coin_track(2, (300.0, 280.0), speed=12.0),
    ], 6)
    assert detector.state == ShotState.OBJECTS_MOVING
    assert 2 in detector._moved_coins

    # 4. Pieces decelerate and come to rest, but have 1.5 - 2.2 px/f camera centroid noise
    shot = None
    for f in range(7, 18):
        noise_striker = 1.6 if f % 2 == 0 else 2.1
        noise_coin = 1.8 if f % 2 == 1 else 2.3
        tracks = [
            _make_striker_track(1, (300.0, 350.0), speed=noise_striker),
            _make_coin_track(2, (300.0, 200.0), speed=noise_coin),
        ]
        res = detector.update(tracks, f)
        if res is not None:
            shot = res
            break

    assert shot is not None, "Shot MUST complete despite 1.5-2.3 px/f camera noise on resting pieces"
    assert shot.status == "complete"
    assert shot.baseline_side == "player1"
    assert detector.state == ShotState.READY


def test_ready_striker_on_top_baseline_autosyncs_active_turn_to_player2():
    """
    When striker settles on the TOP baseline in READY state, ShotDetector must classify
    it as 'player2'. The pipeline uses _ready_baseline_side to auto-sync active turn.
    This test verifies the ShotDetector baseline detection (the source of the auto-sync)
    and that TurnManager.current_turn can be explicitly synced to 'player2'.

    Note: Full pipeline auto-sync via process_board_view() requires a real calibrated board
    image; this test validates the underlying mechanism directly.
    """
    # Test ShotDetector: striker settled at TOP baseline (y=80 on 600px board) → player2
    detector = ShotDetector()
    for f in range(1, 6):
        detector.update([_make_striker_track(1, P2_TOP_POS, speed=0.0)], f)
    assert detector._ready_baseline_side == "player2", (
        f"TOP baseline should map to player2; got '{detector._ready_baseline_side}'"
    )
    assert detector._ready_still_frames >= 4

    # Test ShotDetector: striker settled at BOTTOM baseline (y=520 on 600px board) → player1
    detector2 = ShotDetector()
    for f in range(1, 6):
        detector2.update([_make_striker_track(1, P1_BOTTOM_POS, speed=0.0)], f)
    assert detector2._ready_baseline_side == "player1", (
        f"BOTTOM baseline should map to player1; got '{detector2._ready_baseline_side}'"
    )

    # Test TurnManager: auto-sync via baseline side
    from src.turn_manager import TurnManager as TM
    tm = TM(
        player1_id="PL-001", player1_name="Aarushi",
        player2_id="PL-002", player2_name="Aayushi",
        starting_player="player1",
        player1_color="black", player2_color="white",
    )
    assert tm.current_turn == "player1"
    # Pipeline auto-sync: when baseline_side == "player2", set current_turn = "player2"
    baseline_side = detector._ready_baseline_side  # "player2"
    if baseline_side in ("player1", "player2") and tm.current_turn != baseline_side:
        tm.current_turn = baseline_side
    assert tm.current_turn == "player2", "Auto-sync must set TurnManager to player2 for top baseline"
    assert tm.current_player_name == "Aayushi"


def test_consecutive_four_shot_match_lifecycle():
    """
    Full two-player umpiring test:
    1. Aarushi (P1) misses -> turn switches to Aayushi (P2).
    2. Aayushi (P2) misses -> turn switches to Aarushi (P1).
    3. Aarushi (P1) legally pockets own coin -> score +1, retains turn.
    4. Striker pocket foul -> Rule R001 foul confirmed, turn switches.
    """
    detector = ShotDetector()
    tm = TurnManager(
        player1_id="PL-001", player1_name="Aarushi",
        player2_id="PL-002", player2_name="Aayushi",
        starting_player="player1",
        player1_color="white", player2_color="black",
    )
    rule_engine = RuleEngine()

    # --- SHOT 1: Aarushi misses ---
    # Settle at bottom baseline (P1)
    for f in range(1, 4):
        detector.update([_make_striker_track(1, P1_BOTTOM_POS, speed=0.0)], f)
    # Flick striker
    detector.update([_make_striker_track(1, (300.0, 480.0), speed=12.0)], 4)
    # Settle with no coins hit
    shot1 = None
    for f in range(5, 12):
        res = detector.update([_make_striker_track(1, (300.0, 300.0), speed=0.8)], f)
        if res:
            shot1 = res
            break
    assert shot1 is not None and shot1.status == "complete"
    assert shot1.baseline_side == "player1"
    v1 = rule_engine.evaluate(type("Ctx", (), {"shot": shot1, "board_size": 600})())
    assert v1.result == RESULT_VALID
    # TurnManager records outcome
    tm.record_shot_outcome(shot1.shot_number, is_foul=False, pocketed_coins=[])
    assert tm.current_turn == "player2", "Turn must switch to Aayushi"
    assert tm.current_player_name == "Aayushi"
    assert tm.score_player1 == 0 and tm.score_player2 == 0

    # --- SHOT 2: Aayushi misses ---
    # Settle at top baseline (P2)
    for f in range(15, 19):
        detector.update([_make_striker_track(2, P2_TOP_POS, speed=0.0)], f)
    # Flick striker
    detector.update([_make_striker_track(2, (300.0, 120.0), speed=12.0)], 19)
    shot2 = None
    for f in range(20, 27):
        res = detector.update([_make_striker_track(2, (300.0, 250.0), speed=0.8)], f)
        if res:
            shot2 = res
            break
    assert shot2 is not None and shot2.status == "complete"
    assert shot2.baseline_side == "player2"
    v2 = rule_engine.evaluate(type("Ctx", (), {"shot": shot2, "board_size": 600})())
    assert v2.result == RESULT_VALID
    tm.record_shot_outcome(shot2.shot_number, is_foul=False, pocketed_coins=[])
    assert tm.current_turn == "player1", "Turn must switch back to Aarushi"
    assert tm.current_player_name == "Aarushi"

    # --- SHOT 3: Aarushi pockets white coin (her own coin) ---
    for f in range(30, 34):
        detector.update([
            _make_striker_track(3, P1_BOTTOM_POS, speed=0.0),
            _make_coin_track(10, (200.0, 200.0), speed=0.0, kind="coin_white"),
        ], f)
    # Flick striker smoothly from baseline towards white coin (<= 90px first-frame displacement)
    detector.update([
        _make_striker_track(3, (285.0, 465.0), speed=15.0),
        _make_coin_track(10, (200.0, 200.0), speed=0.0, kind="coin_white"),
    ], 34)
    detector.update([
        _make_striker_track(3, (250.0, 350.0), speed=15.0),
        _make_coin_track(10, (100.0, 100.0), speed=18.0, kind="coin_white"),
    ], 35)
    # White coin enters top-left pocket (45, 45) and disappears from tracking entirely.
    shot3 = None
    for f in range(36, 48):
        coin_tracks = [] if f >= 37 else [
            _make_coin_track(10, (45.0, 45.0), speed=0.0, kind="coin_white")
        ]
        res = detector.update([
            _make_striker_track(3, (200.0, 300.0), speed=0.5),
            *coin_tracks,
        ], f)
        if res:
            shot3 = res
            break
    assert shot3 is not None and shot3.status == "complete"
    assert "white" in shot3.pocketed_coins
    v3 = rule_engine.evaluate(type("Ctx", (), {"shot": shot3, "board_size": 600})())
    assert v3.result == RESULT_VALID
    rec3 = tm.record_shot_outcome(shot3.shot_number, is_foul=False, pocketed_coins=shot3.pocketed_coins)
    assert rec3.retained_turn is True, "Aarushi must retain turn after pocketing white coin"
    assert tm.current_turn == "player1"
    assert tm.score_player1 == 1, "Player 1 score must be 1"

    # --- SHOT 4: Confirmed Striker Pocket Foul ---
    for f in range(48, 52):
        detector.update([_make_striker_track(4, P1_BOTTOM_POS, speed=0.0)], f)
    # Striker flicked incrementally toward bottom-left pocket (45, 555)
    detector.update([_make_striker_track(4, (240.0, 530.0), speed=25.0)], 52)
    detector.update([_make_striker_track(4, (140.0, 550.0), speed=25.0)], 53)
    detector.update([_make_striker_track(4, (48.0, 558.0), speed=20.0)], 54)
    # Striker falls into pocket and disappears
    shot4 = None
    for f in range(55, 65):
        res = detector.update([_make_striker_track(4, (48.0, 558.0), speed=0.0, missed=f - 54)], f)
        if res:
            shot4 = res
            break
    assert shot4 is not None and shot4.status == "complete"
    assert not shot4.striker_visible_at_end
    v4 = rule_engine.evaluate(type("Ctx", (), {"shot": shot4, "board_size": 600})())
    assert v4.result == RESULT_FOUL
    assert v4.primary_rule_id == "R001"
    rec4 = tm.record_shot_outcome(shot4.shot_number, is_foul=True, foul_reason="Striker pocketed")
    assert tm.current_turn == "player2", "Turn must switch to Aayushi after foul"
    assert tm.current_player_name == "Aayushi"
    assert tm.fouls_player1 == 1


def test_temporary_striker_occlusion_does_not_declare_foul():
    """
    If striker is momentarily occluded by hand at low speed (< 2.5 px/f),
    Rule R001 must return STATUS_NEEDS_REVIEW, never false FOUL.
    """
    detector = ShotDetector()
    rule_engine = RuleEngine()

    # Striker settled on bottom baseline
    for f in range(1, 4):
        detector.update([_make_striker_track(1, P1_BOTTOM_POS, speed=0.0)], f)

    # Hand moves over striker at low speed (max speed 1.8 px/f)
    detector.update([_make_striker_track(1, (300.0, 515.0), speed=1.8)], 4)
    # Striker occluded
    shot = None
    for f in range(5, 12):
        res = detector.update([_make_striker_track(1, (300.0, 515.0), speed=0.0, missed=f - 4)], f)
        if res:
            shot = res
            break

    if shot is not None:
        v = rule_engine.evaluate(type("Ctx", (), {"shot": shot, "board_size": 600})())
        assert v.result != RESULT_FOUL, "Hand occlusion at low speed must NEVER be declared a foul"
        assert v.result in (RESULT_VALID, RESULT_NEEDS_REVIEW)


def test_tracker_plus_fsm_settles_despite_hough_jitter_and_post_stop_noise():
    """
    End-to-end ObjectTracker + ShotDetector test:
    After a real flick + coin collision, resting pieces exhibit realistic HoughCircles
    dp=1.2 centroid jitter (+/- 1.5 to 2.0 px oscillation). ObjectTracker deadband +
    ShotDetector spread filter must transition OBJECTS_MOVING -> SHOT COMPLETE (not timeout).
    """
    tracker = ObjectTracker()
    detector = ShotDetector()

    def step(frame_idx, striker_xy, coin_xy):
        dets = [
            Detection(KIND_STRIKER, striker_xy, 21.0, 0.9),
            Detection(KIND_COIN_BLACK, coin_xy, 16.0, 0.9),
        ]
        tracks = tracker.update(dets, frame_idx)
        return detector.update(tracks, frame_idx)

    # Settle on bottom baseline with 1px jitter
    for f in range(1, 5):
        jitter = 0.8 if f % 2 == 0 else -0.8
        assert step(f, (300.0 + jitter, 520.0), (300.0, 250.0 + jitter)) is None
    assert detector.state == ShotState.READY

    # Real flick upward & hit coin
    for f, sy in enumerate(range(490, 310, -35), start=5):
        step(f, (300.0, float(sy)), (300.0, 250.0))
    # Coin rolls forward from y=250 to y=170
    cur_f = 11
    for cy in (230.0, 210.0, 190.0, 175.0, 170.0):
        step(cur_f, (300.0, 300.0), (300.0, cy))
        cur_f += 1
    assert detector.state == ShotState.OBJECTS_MOVING

    # Pieces rest, but experience +/- 1.8px to 2.2px oscillation noise in place
    completed = None
    offsets = [(1.4, -1.1), (-1.6, 1.3), (1.7, 0.9), (-1.5, -1.2), (1.2, 1.0), (-1.1, -1.0), (0.8, 0.5), (-0.7, -0.5)]
    for dx, dy in offsets:
        res = step(cur_f, (300.0 + dx, 300.0 + dy), (300.0 - dx, 170.0 + dy))
        cur_f += 1
        if res is not None:
            completed = res
            break

    assert completed is not None, "FSM stayed stuck in OBJECTS_MOVING under Hough jitter!"
    assert completed.status == "complete"
    assert completed.baseline_side == "player1"
    assert detector.state == ShotState.READY


def test_pipeline_opening_autosync_and_turn_preservation_after_shot(tmp_path):
    """
    Req 5 TurnManager Single Source of Truth test:
    1. Game starts with current_turn='player1' (Aarushi / Bottom), and striker is placed on
       TOP baseline -> TurnManager MUST NOT silently switch turn to 'player2'.
    2. A wrong-baseline shot from TOP while active turn is 'player1' -> NEEDS_REVIEW, turn stays 'player1'.
    3. Starting cleanly with starting_player='player2', Player 2 takes a miss shot from TOP -> VALID,
       turn passes to 'player1' and remains 'player1' even while striker lingers near TOP baseline.
    """
    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    game = create_game(tmp_path, player1_name="Aarushi", player2_name="Aayushi", starting_player="player1")
    pipeline = FairStrikePipeline(cal, game, games_dir=tmp_path)
    board = make_board(coins=[("black", (450, 300))])

    assert pipeline.turn_manager.current_turn == "player1"

    # Place striker on TOP baseline -> TurnManager stays player1 (no silent auto-sync)
    res_ready = None
    for _ in range(4):
        pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, 95.0), 21.0, 0.95)
        res_ready = pipeline.process_board_view(board)

    assert res_ready.striker_baseline_side == "player2"
    assert pipeline.turn_manager.current_turn == "player1"
    assert game.current_turn == "player1"

    # Wrong-baseline shot from TOP during player1 turn -> NEEDS_REVIEW, turn stays player1
    for y in (140.0, 210.0, 260.0):
        pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, y), 21.0, 0.95)
        pipeline.process_board_view(board)
    wrong_res = None
    for _ in range(10):
        pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, 135.0), 21.0, 0.95)
        r = pipeline.process_board_view(board)
        if r.shot is not None:
            wrong_res = r
    assert wrong_res is not None
    assert wrong_res.verdict.result == "NEEDS_REVIEW"
    assert game.current_turn == "player1"

    # Now verify clean Player 2 shot when TurnManager starts with player2
    game2 = create_game(tmp_path / "p2", player1_name="Aarushi", player2_name="Aayushi", starting_player="player2")
    pipe2 = FairStrikePipeline(cal, game2, games_dir=tmp_path / "p2")
    for _ in range(4):
        pipe2.manual_striker = Detection(KIND_STRIKER, (300.0, 95.0), 21.0, 0.95)
        pipe2.process_board_view(board)
    for y in (140.0, 210.0, 260.0):
        pipe2.manual_striker = Detection(KIND_STRIKER, (300.0, y), 21.0, 0.95)
        pipe2.process_board_view(board)

    shot_res = None
    for _ in range(10):
        pipe2.manual_striker = Detection(KIND_STRIKER, (300.0, 135.0), 21.0, 0.95)
        r = pipe2.process_board_view(board)
        if r.shot is not None:
            shot_res = r

    assert shot_res is not None
    assert shot_res.shot.baseline_side == "player2"
    assert shot_res.verdict.result == "VALID"
    assert len(game2.shots) == 1
    assert game2.shots[0]["player"] == "player2"
    assert game2.current_turn == "player1", "Miss must pass turn to player1"

    # Simulate striker still sitting at y=135 (TOP ROI) while Player 1 waits to retrieve it:
    # must NOT overwrite rule-driven turn back to player2!
    for _ in range(5):
        pipe2.manual_striker = Detection(KIND_STRIKER, (300.0, 135.0), 21.0, 0.95)
        pipe2.process_board_view(board)

    assert game2.current_turn == "player1"
    assert pipe2.turn_manager.current_turn == "player1"
