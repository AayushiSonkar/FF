"""
ACCEPTANCE TESTS: Shot FSM turn-switching lifecycle – 6 camera scenarios.

These tests verify the full end-to-end flow from striker flick → shot completion
→ turn switching (or retention) WITHOUT any real camera or Firebase.

Setup mirrors the real Aarushi (player1 / bottom) vs Aayushi (player2 / top) match:
  - Bottom baseline (y ≈ 520 in board-view coords) → Player 1 (Aarushi)
  - Top    baseline (y ≈  80 in board-view coords) → Player 2 (Aayushi)

Coordinate system: board-view 600 × 600 px.
Thresholds used: stop_frames=3, max_shot_frames=100 (for fast unit-test cycles).
"""

from __future__ import annotations

import pytest

from src.shot.shot_detector import ShotDetector, ShotParams, ShotState
from src.tracking.object_tracker import Track
from src.turn_manager import TurnManager

# ── helpers ──────────────────────────────────────────────────────────────────

PARAMS = ShotParams(stop_frames=3, max_shot_frames=100)
BOARD_SIZE = 600

# Board-view Y positions that fall inside each player's baseline ROI.
# get_striker_baseline_side uses BOARD_VIEW_SIZE=600:
#   player1 (bottom): y in [450, 570]
#   player2 (top):    y in [ 30, 150]
P1_BOTTOM_Y = 520   # Aarushi – bottom baseline
P2_TOP_Y    =  80   # Aayushi – top baseline
MID_X       = 300   # horizontal centre


def _striker(tid, pos, speed=0.0, missed=0):
    vx = speed  # treat speed as x-velocity for simplicity
    return Track(tid, "striker", pos, 0, velocity=(vx, 0.0), hits=10, missed=missed)


def _coin(tid, pos, speed=0.0, missed=0, kind="coin_black"):
    return Track(tid, kind, pos, 0, velocity=(speed, 0.0), hits=10, missed=missed)


def _settle(detector, pos, still_frames=4, coins=(), frame_start=1):
    """Run the detector for `still_frames` frames with the striker stationary at `pos`."""
    tracks = [_striker(1, pos)] + list(coins)
    result = None
    for i in range(still_frames):
        result = detector.update(tracks, frame_start + i) or result
    return result, frame_start + still_frames


def _flick(detector, start_pos, end_pos, speed=10.0, coins=(), frame_start=1):
    """Single frame: striker moving fast – shot starts."""
    tracks = [_striker(1, start_pos, speed=speed)] + list(coins)
    return detector.update(tracks, frame_start), frame_start + 1


def _objects_phase(detector, striker_pos, coin_specs, still_frames=4, frame_start=1):
    """Run objects-moving phase: first a couple of moving frames, then settle."""
    result = None
    # 2 moving frames
    moving_tracks = [_striker(1, striker_pos)] + [
        _coin(tid, pos, speed=spd, missed=miss)
        for tid, pos, spd, miss in coin_specs
    ]
    for i in range(2):
        result = detector.update(moving_tracks, frame_start + i) or result
    frame_start += 2
    # still frames to complete
    still_tracks = [_striker(1, striker_pos)] + [
        _coin(tid, pos, speed=0.0, missed=miss)
        for tid, pos, spd, miss in coin_specs
    ]
    for i in range(still_frames):
        result = detector.update(still_tracks, frame_start + i) or result
    return result, frame_start + still_frames


def _make_tm():
    return TurnManager(
        "PL-001", "Aarushi",
        "PL-002", "Aayushi",
        starting_player="player1",
        player1_color="black",
        player2_color="white",
    )


# ── TEST 1: Player 1 misses → turn switches to Player 2 ─────────────────────

def test_01_player1_miss_switches_turn_to_player2():
    """
    Aarushi (bottom, player1) takes a shot. No coin pocketed, no foul.
    Shot must COMPLETE and turn must switch to Aayushi (player2).
    """
    detector = ShotDetector(PARAMS)
    tm = _make_tm()

    coins = [_coin(2, (200, 200)), _coin(3, (400, 400))]

    # Settle at bottom baseline
    _, f = _settle(detector, (MID_X, P1_BOTTOM_Y), coins=coins, frame_start=1)
    assert detector.state == ShotState.READY
    assert detector._ready_baseline_side == "player1"

    # Flick striker
    _, f = _flick(detector, (MID_X, P1_BOTTOM_Y), (MID_X, P1_BOTTOM_Y - 50), speed=9.0,
                  coins=coins, frame_start=f)
    assert detector.state in (ShotState.STRIKER_MOVING, ShotState.OBJECTS_MOVING)

    # Objects settle (no pocketed coin – coins stay on board)
    coin_specs = [(2, (200, 200), 0.0, 0), (3, (400, 400), 0.0, 0)]
    shot, f = _objects_phase(detector, (MID_X, P1_BOTTOM_Y - 50), coin_specs, frame_start=f)

    assert shot is not None, "Shot must complete"
    assert shot.status == "complete"
    assert shot.baseline_side == "player1"
    assert shot.pocketed_coins == []

    # Wire through TurnManager
    tm.start_shot()
    rec = tm.record_shot_outcome(
        shot_number=shot.shot_number,
        is_foul=False,
        pocketed_coins=shot.pocketed_coins,
    )
    assert rec.retained_turn is False
    assert tm.current_turn == "player2", "Turn must switch to Aayushi"
    assert tm.current_player_name == "Aayushi"
    assert tm.shots_player1 == 1


# ── TEST 2: Player 2 misses → turn switches back to Player 1 ────────────────

def test_02_player2_miss_switches_turn_back_to_player1():
    """
    Aayushi (top, player2) takes a shot after turn switched. No pocket. Turn → Aarushi.
    """
    detector = ShotDetector(PARAMS)
    tm = _make_tm()
    # Simulate: player1 already took shot and missed → turn is now player2
    tm.start_shot()
    tm.record_shot_outcome(shot_number=1, is_foul=False, pocketed_coins=[])
    assert tm.current_turn == "player2"

    # Reset detector for player2 shot
    detector.reset()
    coins = [_coin(2, (300, 300))]

    _, f = _settle(detector, (MID_X, P2_TOP_Y), coins=coins, frame_start=1)
    assert detector._ready_baseline_side == "player2"

    _, f = _flick(detector, (MID_X, P2_TOP_Y), (MID_X, P2_TOP_Y + 50), speed=9.0,
                  coins=coins, frame_start=f)

    coin_specs = [(2, (300, 300), 0.0, 0)]
    shot, _ = _objects_phase(detector, (MID_X, P2_TOP_Y + 50), coin_specs, frame_start=f)

    assert shot is not None and shot.status == "complete"
    assert shot.baseline_side == "player2"

    tm.start_shot()
    rec = tm.record_shot_outcome(
        shot_number=shot.shot_number,
        is_foul=False,
        pocketed_coins=[],
    )
    assert rec.retained_turn is False
    assert tm.current_turn == "player1", "Turn must return to Aarushi"
    assert tm.shots_player2 == 1


# ── TEST 3: Player pockets own coin → score +1, turn retained ───────────────

def test_03_player1_pockets_own_coin_retains_turn():
    """
    Aarushi (player1 / black coins) pockets one of her black coins.
    Score must increase by 1 and she KEEPS the turn.
    """
    tm = _make_tm()
    # player1_color="black" so pocketing "black" gives player1 a point
    tm.start_shot()
    rec = tm.record_shot_outcome(
        shot_number=1,
        is_foul=False,
        pocketed_coins=["black"],
    )
    assert rec.retained_turn is True, "Should retain turn after own coin pocketed"
    assert tm.score_player1 == 1
    assert tm.score_player2 == 0
    assert tm.current_turn == "player1", "Aarushi keeps the turn"


# ── TEST 4: Player commits foul → foul count +1, score penalty, turn switches ─

def test_04_foul_switches_turn_and_applies_penalty():
    """
    A foul is recorded for player1. Foul count increments, score penalised, turn switches.
    """
    tm = _make_tm()
    tm.add_score("player1", 3)   # give player1 some points first so penalty doesn't go negative
    assert tm.score_player1 == 3

    tm.start_shot()
    rec = tm.record_shot_outcome(
        shot_number=1,
        is_foul=True,
        foul_reason="Striker pocketed",
        pocketed_coins=[],
    )
    assert rec.foul_status is True
    assert rec.retained_turn is False
    assert tm.fouls_player1 == 1
    assert tm.score_player1 == 2, "Penalty: 3 - 1 = 2"
    assert tm.current_turn == "player2"


# ── TEST 5: Placement adjustment is NOT recorded as a shot ──────────────────

def test_05_placement_adjustment_is_not_a_shot():
    """
    Player adjusts striker position at the baseline (small slow movement).
    The FSM must NOT record this as a shot. It should return to READY with shot_count=0.
    """
    detector = ShotDetector(PARAMS)

    # Settle striker at bottom baseline
    _, f = _settle(detector, (MID_X, P1_BOTTOM_Y), frame_start=1)
    assert detector.state == ShotState.READY

    # Slow sideways adjustment (speed = 4 px/frame → above move_threshold=3, starts STRIKER_MOVING)
    # but displacement is tiny and speed stays well below 7, no coins move
    detector.update([_striker(1, (MID_X, P1_BOTTOM_Y), speed=4.0)], f)
    f += 1
    assert detector.state == ShotState.STRIKER_MOVING

    # Striker settles at new position – NOT a shot (disp < 25, no coins moved, speed < 7)
    for i in range(5):
        detector.update([_striker(1, (MID_X + 10, P1_BOTTOM_Y))], f + i)
    f += 5

    assert detector.state == ShotState.READY, "FSM must reset to READY – placement only"
    assert detector.shot_count == 0, "No shot must be recorded for a placement adjustment"


# ── TEST 6: No duplicate shots on repeated frames after completion ───────────

def test_06_no_duplicate_shots_after_completion():
    """
    After a shot completes, the FSM resets to READY.
    Repeated identical still frames must NOT produce a second ShotInfo.
    """
    detector = ShotDetector(PARAMS)

    coins = [_coin(2, (200, 200))]

    _, f = _settle(detector, (MID_X, P1_BOTTOM_Y), coins=coins, frame_start=1)

    # Flick
    detector.update([_striker(1, (MID_X, P1_BOTTOM_Y), speed=10.0)] + coins, f)
    f += 1

    # Coin gets struck and moves
    detector.update([_striker(1, (MID_X, P1_BOTTOM_Y - 20)), _coin(2, (200, 230), speed=8.0)], f)
    f += 1

    # Everything settles – first shot completes
    shot = None
    for i in range(5):
        result = detector.update(
            [_striker(1, (MID_X, P1_BOTTOM_Y - 20)), _coin(2, (200, 230))],
            f + i,
        )
        if result is not None:
            shot = result
    f += 5

    assert shot is not None, "First shot must complete"
    assert shot.shot_number == 1
    assert detector.state == ShotState.READY
    assert detector.shot_count == 1

    # Keep sending the same still frames – no second shot must be produced
    extra_shots = []
    for i in range(10):
        result = detector.update(
            [_striker(1, (MID_X, P1_BOTTOM_Y - 20)), _coin(2, (200, 230))],
            f + i,
        )
        if result is not None:
            extra_shots.append(result)

    assert extra_shots == [], f"No duplicate shots expected, got: {extra_shots}"
    assert detector.shot_count == 1, "Shot count must remain 1"


# ── Bonus: pre-shot hand occlusion does NOT trigger premature OBJECTS_MOVING ─

def test_bonus_hand_occlusion_during_placement_does_not_trigger_shot():
    """
    When a player places the striker on the baseline, their hand may briefly
    occlude the striker (missed=1 for one frame). This must NOT be treated as
    a shot fired, since max_striker_speed was low.
    """
    detector = ShotDetector(PARAMS)

    coins = [_coin(2, (200, 200)), _coin(3, (400, 300))]

    # Striker settles at bottom baseline
    _, f = _settle(detector, (MID_X, P1_BOTTOM_Y), coins=coins, frame_start=1)
    assert detector.state == ShotState.READY

    # Slow movement while placing (speed 4 → enters STRIKER_MOVING)
    detector.update([_striker(1, (MID_X, P1_BOTTOM_Y), speed=4.0)] + coins, f)
    f += 1
    assert detector.state == ShotState.STRIKER_MOVING

    # Hand occludes striker for 1 frame (missed=1) but striker was moving SLOWLY
    detector.update([_striker(1, (MID_X, P1_BOTTOM_Y), speed=0.0, missed=1)] + coins, f)
    f += 1

    # Striker reappears, now settling
    for i in range(5):
        detector.update([_striker(1, (MID_X, P1_BOTTOM_Y))] + coins, f + i)
    f += 5

    # FSM must have returned to READY, NOT gone to OBJECTS_MOVING
    assert detector.state == ShotState.READY, (
        "Brief occlusion at low speed must NOT trigger OBJECTS_MOVING"
    )
    assert detector.shot_count == 0, "No shot fired during placement occlusion"
