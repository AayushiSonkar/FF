"""UNIT TEST: shot state machine with hand-made tracks (no CV, deterministic)."""

from src.shot.shot_detector import ShotDetector, ShotParams, ShotState
from src.tracking.object_tracker import Track


def striker_track(pos, speed=0.0, missed=0, tid=1):
    return Track(tid, "striker", pos, 0, velocity=(0.0, speed), hits=10, missed=missed)


def coin_track(tid, pos, speed=0.0, missed=0):
    return Track(tid, "coin_black", pos, 0, velocity=(speed, 0.0), hits=10, missed=missed)


PARAMS = ShotParams(stop_frames=3, max_shot_frames=50)


def run_still(detector, frames, start, builder):
    result = None
    for i in range(frames):
        result = detector.update(builder(), start + i) or result
    return result


def test_ready_stays_ready_when_nothing_moves():
    detector = ShotDetector(PARAMS)
    run_still(detector, 5, 1, lambda: [striker_track((300, 520)), coin_track(2, (200, 200))])
    assert detector.state == ShotState.READY


def test_full_valid_shot_cycle():
    detector = ShotDetector(PARAMS)
    run_still(detector, 3, 1, lambda: [striker_track((300, 520)), coin_track(2, (200, 200))])

    detector.update([striker_track((300, 480), 8), coin_track(2, (200, 200))], 4)
    assert detector.state == ShotState.STRIKER_MOVING

    detector.update([striker_track((300, 400), 8), coin_track(2, (205, 200), 6)], 5)
    assert detector.state == ShotState.OBJECTS_MOVING

    detector.update([striker_track((300, 380), 0.5), coin_track(2, (260, 200), 0.5)], 6)
    shot = run_still(detector, 4, 7, lambda: [striker_track((300, 380)), coin_track(2, (260, 200))])

    assert shot is not None and shot.status == "complete" and shot.shot_number == 1
    assert shot.striker_start == (300, 520)
    assert shot.striker_end == (300, 380) and shot.striker_visible_at_end
    assert shot.moved_coin_ids == [2]
    assert shot.coins_before == 1 and shot.coins_after == 1 and shot.anomalies == []
    assert detector.state == ShotState.READY


def test_striker_vanishing_counts_as_shot_with_missing_striker():
    detector = ShotDetector(PARAMS)
    run_still(detector, 3, 1, lambda: [striker_track((100, 520)), coin_track(2, (300, 300))])
    detector.update([striker_track((60, 560), 9), coin_track(2, (300, 300))], 4)
    detector.update([striker_track((40, 580), 0, missed=1), coin_track(2, (300, 300))], 5)
    shot = run_still(detector, 4, 6, lambda: [striker_track((40, 580), 0, missed=2), coin_track(2, (300, 300))])
    assert shot is not None and not shot.striker_visible_at_end
    assert shot.striker_end == (60, 560)  # last seen position


def test_striker_only_adjustment_is_not_a_shot():
    detector = ShotDetector(PARAMS)
    run_still(detector, 3, 1, lambda: [striker_track((300, 520))])
    detector.update([striker_track((320, 520), 6)], 4)
    assert detector.state == ShotState.STRIKER_MOVING
    result = run_still(detector, 4, 5, lambda: [striker_track((320, 520))])
    assert result is None and detector.state == ShotState.READY and detector.shot_count == 0


def test_lost_coin_is_reported():
    detector = ShotDetector(PARAMS)
    run_still(detector, 3, 1, lambda: [striker_track((300, 520)), coin_track(2, (200, 200)), coin_track(3, (400, 400))])
    detector.update([striker_track((300, 450), 8), coin_track(2, (200, 200)), coin_track(3, (400, 400))], 4)
    detector.update([striker_track((300, 420), 8), coin_track(2, (210, 200), 7), coin_track(3, (400, 400))], 5)
    shot = run_still(detector, 5, 6, lambda: [striker_track((300, 420)), coin_track(2, (210, 200), missed=1), coin_track(3, (400, 400))])
    assert shot.lost_coin_ids == [2] and shot.coins_before == 2 and shot.coins_after == 1


def test_timeout_sets_anomaly():
    detector = ShotDetector(ShotParams(stop_frames=3, max_shot_frames=10))
    run_still(detector, 3, 1, lambda: [striker_track((300, 520)), coin_track(2, (200, 200))])
    detector.update([striker_track((300, 480), 8), coin_track(2, (200, 200))], 4)
    shot = None
    for i in range(5, 20):  # coin hamesha move karta dikhta hai
        shot = detector.update([striker_track((300, 400), 0), coin_track(2, (200 + i, 200), 5)], i) or shot
    assert shot is not None and shot.status == "timeout" and "timeout" in shot.anomalies


def test_shot_info_to_dict_has_duration():
    detector = ShotDetector(PARAMS)
    run_still(detector, 3, 1, lambda: [striker_track((300, 520))])
    detector.update([striker_track((300, 480), 8)], 4)
    detector.update([striker_track((300, 470), 0, missed=1)], 5)
    shot = run_still(detector, 4, 6, lambda: [striker_track((300, 470), 0, missed=2)])
    data = shot.to_dict()
    assert data["duration_frames"] == shot.end_frame - shot.start_frame
    assert data["shot_number"] == 1


def test_valid_shot_counted_even_without_pocketing_or_moving_coins():
    detector = ShotDetector(PARAMS)
    # Ready on baseline
    run_still(detector, 3, 1, lambda: [striker_track((300, 520)), coin_track(2, (200, 200))])
    # Striker fired with high speed and displacement across the board
    detector.update([striker_track((300, 440), 9), coin_track(2, (200, 200))], 4)
    detector.update([striker_track((300, 360), 8), coin_track(2, (200, 200))], 5)
    # Striker comes to rest without hitting coin 2
    shot = run_still(detector, 4, 6, lambda: [striker_track((300, 350), 0.5), coin_track(2, (200, 200))])
    assert shot is not None
    assert shot.shot_number == 1
    assert shot.status == "complete"
    assert shot.pocketed_coins == []
    assert detector.state == ShotState.READY


def test_coin_pocket_detection_near_pocket():
    detector = ShotDetector(PARAMS)
    # Board size is 600, corner pockets near (45, 45), (555, 45), (45, 555), (555, 555)
    # Initial state: coin 2 (black) at (100, 500)
    run_still(detector, 3, 1, lambda: [striker_track((300, 520)), coin_track(2, (100, 500))])
    # Striker fired towards coin
    detector.update([striker_track((250, 510), 8), coin_track(2, (80, 520), 8)], 4)
    # Coin moves close to bottom-left pocket (45, 555)
    detector.update([striker_track((220, 505), 5), coin_track(2, (50, 550), 7)], 5)
    # Coin enters pocket and is lost/missed
    shot = run_still(detector, 4, 6, lambda: [striker_track((200, 500), 0), coin_track(2, (50, 550), missed=1)])
    assert shot is not None
    assert shot.lost_coin_ids == [2]
    assert "black" in shot.pocketed_coins
