"""UNIT TEST: object tracker (synthetic detections, deterministic)."""

from src.objects.detection_common import KIND_COIN_BLACK, KIND_COIN_WHITE, KIND_STRIKER, Detection
from src.tracking.object_tracker import ObjectTracker


def coin(x, y, kind=KIND_COIN_BLACK):
    return Detection(kind, (x, y), 13, 0.9)


def test_new_detections_get_unique_ids():
    tracker = ObjectTracker()
    tracks = tracker.update([coin(100, 100), coin(300, 300)], 1)
    assert [t.track_id for t in tracks] == [1, 2]


def test_same_object_keeps_id_and_gets_velocity():
    tracker = ObjectTracker()
    tracker.update([coin(100, 100)], 1)
    tracks = tracker.update([coin(110, 100)], 2)
    assert len(tracks) == 1 and tracks[0].track_id == 1
    assert tracks[0].velocity[0] > 0 and tracks[0].speed > 3
    assert tracks[0].last_seen == 2


def test_far_detection_creates_new_track():
    tracker = ObjectTracker(max_distance=30)
    tracker.update([coin(100, 100)], 1)
    tracks = tracker.update([coin(400, 400)], 2)
    assert len(tracks) == 2


def test_striker_and_coin_are_not_mixed():
    tracker = ObjectTracker()
    tracker.update([Detection(KIND_STRIKER, (100, 100), 20, 0.9)], 1)
    tracks = tracker.update([coin(102, 100)], 2)
    assert len(tracks) == 2  # striker group != coin group


def test_missing_object_marked_then_deleted():
    tracker = ObjectTracker(max_missed=2)
    tracker.update([coin(100, 100)], 1)
    track = tracker.update([], 2)[0]
    assert track.missed == 1 and not track.visible and track.speed == 0
    assert track.position == (100, 100)  # last known position yaad rehti hai
    tracker.update([], 3)
    assert tracker.update([], 4) == []


def test_reappearing_object_is_matched_again():
    tracker = ObjectTracker()
    tracker.update([coin(100, 100)], 1)
    tracker.update([], 2)
    tracks = tracker.update([coin(104, 100)], 3)
    assert len(tracks) == 1 and tracks[0].track_id == 1 and tracks[0].visible


def test_color_flicker_does_not_break_coin_track():
    tracker = ObjectTracker()
    tracker.update([coin(100, 100, KIND_COIN_BLACK)], 1)
    tracks = tracker.update([coin(102, 100, KIND_COIN_WHITE)], 2)
    assert len(tracks) == 1


def test_reset_clears_everything():
    tracker = ObjectTracker()
    tracker.update([coin(100, 100)], 1)
    tracker.reset()
    assert tracker.tracks == []
    assert tracker.update([coin(5, 5)], 1)[0].track_id == 1
