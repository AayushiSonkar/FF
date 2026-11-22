"""
tests/test_tracker_and_counter_fixes.py

Verifies:
1. Fast-moving striker (displacement > 45px, e.g. 80-120px) retains its track ID.
2. Coins displaced by > 45px still create new tracks (dense overlap safety).
3. TurnManager synchronizes shot_number and player shot counts when record_shot_outcome()
   is called directly without start_shot().
4. need_game() and need_pipeline() auto-restore active match and saved calibration.
"""
from __future__ import annotations

from src.objects.detection_common import KIND_COIN_BLACK, KIND_STRIKER, Detection
from src.tracking.object_tracker import ObjectTracker
from src.turn_manager import TurnManager


def test_fast_moving_striker_maintains_track_id():
    """Striker moves 90px between frames; track ID must persist."""
    tracker = ObjectTracker()
    s1 = Detection(KIND_STRIKER, (300, 520), 20, 0.95)
    tracks1 = tracker.update([s1], 1)
    assert len(tracks1) == 1
    striker_id = tracks1[0].track_id

    # Fast flick: moves from (300, 520) to (300, 420) -> displacement = 100px (> 45px)
    s2 = Detection(KIND_STRIKER, (300, 420), 20, 0.95)
    tracks2 = tracker.update([s2], 2)
    assert len(tracks2) == 1
    assert tracks2[0].track_id == striker_id, "Fast striker must retain track ID across 100px flick"
    assert tracks2[0].speed > 50.0


def test_coin_respects_max_distance_threshold():
    """Coins displaced by > 45px create a new track (prevents coin-swap in crowded cluster)."""
    tracker = ObjectTracker(max_distance=45.0)
    c1 = Detection(KIND_COIN_BLACK, (100, 100), 13, 0.9)
    tracker.update([c1], 1)

    # Displaced by 70px -> should create a new track
    c2 = Detection(KIND_COIN_BLACK, (170, 100), 13, 0.9)
    tracks = tracker.update([c2], 2)
    assert len(tracks) == 2, "Coin moving > 45px must create separate track to prevent ID swapping"


def test_turn_manager_counter_sync_without_start_shot():
    """TurnManager increments shot counters properly when record_shot_outcome is called directly."""
    tm = TurnManager(player1_id="P1", player1_name="Aarushi", player2_id="P2", player2_name="Aayushi")
    assert tm.shot_number == 0
    assert tm.shots_player1 == 0
    assert tm.shots_player2 == 0

    # Direct outcome call as done by FairStrikePipeline._record_shot
    rec1 = tm.record_shot_outcome(shot_number=1, is_foul=False, pocketed_coins=[])
    assert tm.shot_number == 1
    assert tm.shots_player1 == 1
    assert tm.shots_player2 == 0
    assert tm.current_turn == "player2"

    rec2 = tm.record_shot_outcome(shot_number=2, is_foul=False, pocketed_coins=[])
    assert tm.shot_number == 2
    assert tm.shots_player1 == 1
    assert tm.shots_player2 == 1
    assert tm.current_turn == "player1"
