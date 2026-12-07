"""
tests/test_real_world_accuracy_repair.py

Evidence-based regression & replay tests grounded in real match logs
(game_035, game_074, game_079, game_124, game_125) and Phase 2-7 repairs.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.board.board_calibration import compute_calibration
from src.camera.replay_camera import ExpectedShot, ReplayCamera, evaluate_replay_sequence
from src.firebase.firestore_manager import FirestoreManager
from src.game_manager import create_game
from src.objects.coin_detection import detect_coins
from src.objects.detection_common import KIND_COIN_BLACK, KIND_COIN_WHITE, KIND_STRIKER, Detection, distance
from src.objects.striker_detection import detect_striker
from src.pipeline import FairStrikePipeline
from src.rules.rule_engine import RESULT_FOUL, RESULT_NEEDS_REVIEW, RESULT_VALID
from src.shot.shot_detector import ShotDetector, ShotParams, ShotState
from src.tracking.object_tracker import ObjectTracker, Track
from tests.conftest import make_board
from tests.test_firestore_manager import MockFirestoreClient


def _track(tid: int, kind: str, pos, vx: float = 0.0, vy: float = 0.0, missed: int = 0, hits: int = 4) -> Track:
    return Track(
        track_id=tid,
        kind=kind,
        position=(float(pos[0]), float(pos[1])),
        last_seen=1,
        velocity=(float(vx), float(vy)),
        hits=hits,
        missed=missed,
        history=[(float(pos[0]), float(pos[1]))],
    )


def _make_pipeline(tmp_path, starting="player1"):
    mc = MockFirestoreClient()
    fm = FirestoreManager(client=mc)
    game = create_game(
        tmp_path,
        player1_id="aarushi", player1_name="Aarushi", player1_color="black",
        player2_id="deeksha", player2_name="DEEKSHA", player2_color="white",
        starting_player=starting,
    )
    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path, firestore=fm)
    return game, pipe, mc


def test_real_calibrated_frames_no_rosette_false_detections():
    """
    Reproduces false wood-petal & shadow detections inside center rosette
    observed on game_035, game_074, and game_079 calibrated real frames.
    """
    games_dir = Path(r"D:\FairStrike_Final\data\games")
    if not games_dir.exists():
        pytest.skip("Real match assets not available")

    # game_079 ground truth: exactly 6 black + 6 white (0 false rosette petals)
    img79 = cv2.imread(str(games_dir / "game_079" / "board_calibrated.jpg"))
    st79 = detect_striker(img79)
    coins79 = detect_coins(img79, exclude=[st79.best] if st79.best else [])
    assert st79.best is not None
    assert coins79.counts["coin_black"] == 6
    assert coins79.counts["coin_white"] == 6
    assert not any(distance(c.center, (361, 299)) < 15.0 or distance(c.center, (295, 361)) < 15.0 for c in coins79.coins)

    # game_074: neither the false white (242, 309) nor false black (286, 373) on rosette
    img74 = cv2.imread(str(games_dir / "game_074" / "board_calibrated.jpg"))
    st74 = detect_striker(img74)
    coins74 = detect_coins(img74, exclude=[st74.best] if st74.best else [])
    assert not any(distance(c.center, (242, 309)) < 18.0 or distance(c.center, (286, 373)) < 18.0 for c in coins74.coins)
    assert coins74.counts["coin_white"] == 2

    # game_035: false white rosette petals (363, 329) & (241, 303) rejected; real coin kept
    img35 = cv2.imread(str(games_dir / "game_035" / "board_calibrated.jpg"))
    st35 = detect_striker(img35)
    coins35 = detect_coins(img35, exclude=[st35.best] if st35.best else [])
    assert not any(distance(c.center, (363, 329)) < 18.0 or distance(c.center, (241, 303)) < 18.0 for c in coins35.coins)
    assert any(distance(c.center, (307, 357)) < 20.0 and c.kind == KIND_COIN_WHITE for c in coins35.coins)


def test_game125_corner_flicker_58px_and_stale_track_396_never_score():
    """
    Reproduces game_125 S01/S03/S16/S18/S22/S23/S25 where transient detections
    (inBef=False at 57-65px from pocket) or lingering track IDs double-scored.
    """
    det = ShotDetector(ShotParams(stop_frames=3))
    for f in range(1, 5):
        det.update([_track(1, "striker", (300, 110)), _track(2, "coin_black", (220, 340))], f)

    # Flick striker to center; transient corner noise spawns near top-left (65, 99) -> dist=57.7
    det.update([
        _track(1, "striker", (300, 220), vy=22.0),
        _track(2, "coin_black", (220, 340)),
        _track(50, "coin_black", (65, 99), vx=0.0, vy=0.0, hits=1),
    ], 5)
    det.update([
        _track(1, "striker", (300, 320), vy=18.0),
        _track(2, "coin_black", (220, 340)),
        _track(51, "coin_black", (66, 98), vx=0.0, vy=0.0, hits=1),
    ], 6)

    shot = None
    for f in range(7, 15):
        shot = det.update([_track(1, "striker", (300, 330)), _track(2, "coin_black", (220, 340))], f) or shot

    assert shot is not None
    assert shot.pocketed_coins == [], f"Stationary 58px corner flicker wrongly pocketed: {shot.pocketed_coin_details}"


def test_game125_micro_wiggle_1_to_8px_never_becomes_shot():
    """
    Reproduces game_125 S06/S11/S13/S14/S15/S21/S23 where 1.7-8.5px baseline jitter
    plus a 1-frame noise coin speed spike triggered phantom shots & wrong turn swaps.
    """
    det = ShotDetector(ShotParams(stop_frames=3))
    for f in range(1, 5):
        det.update([_track(1, "striker", (286, 513)), _track(10, "coin_white", (350, 285))], f)

    # 1-frame baseline wiggle (< 6px) + 1-frame transient speed glitch on coin 10 without net displacement
    det.update([_track(1, "striker", (288, 511), vx=2.5, vy=-3.5), _track(10, "coin_white", (354, 285), vx=6.0)], 5)
    for f in range(6, 12):
        res = det.update([_track(1, "striker", (287, 512)), _track(10, "coin_white", (350, 285))], f)
        assert res is None
    assert det.shot_count == 0
    assert det.state == ShotState.READY


def test_tracker_preserves_coin_identity_across_brief_blur_and_purges_missed():
    """Fast moving coin survives 1-frame blur/occlusion and vanished tracks purge cleanly."""
    tracker = ObjectTracker(max_distance=45.0, max_missed=10)
    tracker.update([Detection(KIND_COIN_BLACK, (100.0, 100.0), 16.0, 0.9)], 1)
    t2 = tracker.update([Detection(KIND_COIN_BLACK, (130.0, 120.0), 16.0, 0.9)], 2)
    tid = t2[0].track_id
    # Frame 3: 1-frame motion blur/occlusion (0 detections)
    tracker.update([], 3)
    # Frame 4: reappears ahead along predicted trajectory (~55px from frame 2 position)
    t4 = tracker.update([Detection(KIND_COIN_BLACK, (155.0, 138.0), 16.0, 0.9)], 4)
    assert len(t4) == 1 and t4[0].track_id == tid, "Coin lost identity during 1-frame blur"
    # Vanished coin purged on demand
    tracker.update([], 5)
    tracker.purge_missed_tracks()
    assert len(tracker.tracks) == 0


def test_shot_owner_locked_on_start_and_needs_review_on_frame_drop(tmp_path):
    """Owner is locked immediately on launch frame; frame drop during coin loss -> NEEDS_REVIEW."""
    game, pipe, _ = _make_pipeline(tmp_path, starting="player1")
    for _ in range(4):
        res = pipe.process_board_view(make_board(striker=(300, 520), coins=[("black", (200, 200))]))
        assert res.locked_shot_owner is None

    # Shot launches -> locked_shot_owner set immediately in IN_PROGRESS frame
    launch = pipe.process_board_view(make_board(striker=(300, 445), coins=[("black", (200, 200))]))
    assert launch.locked_shot_owner == "player1"
    assert "Aarushi" in launch.live_message

    # Simulate dropped frame + lost coin -> must not auto-mark VALID
    pipe.shot_detector._frame_drop_detected = True
    done = None
    for _ in range(8):
        out = pipe.process_board_view(make_board(striker=(300, 350), coins=[]))
        done = out if out.shot is not None else done
    assert done is not None
    assert done.verdict.result in (RESULT_NEEDS_REVIEW, "UNKNOWN")
    assert done.verdict.is_unknown
    assert game.shots[0]["verdict_details"]["shot_id"] == "shot_001"
    assert game.shots[0]["verdict_details"]["shooter_id"] == "aarushi"


def test_idempotent_record_shot_never_double_scores(tmp_path):
    """Submitting the same shot_number twice to Pipeline._record_shot scores exactly once."""
    game, pipe, _ = _make_pipeline(tmp_path, starting="player1")
    for _ in range(4):
        pipe.process_board_view(make_board(striker=(300, 520), coins=[("black", (140, 140))]))
    for sxy, cxy in [((250, 440), (105, 105)), ((200, 350), (65, 65)), ((180, 300), None)]:
        coins = [("black", cxy)] if cxy else []
        pipe.process_board_view(make_board(striker=sxy, coins=coins))
    res = None
    for _ in range(8):
        out = pipe.process_board_view(make_board(striker=(180, 295), coins=[]))
        res = out if out.shot is not None else res
    assert res is not None and game.score_player1 == 1
    # Replay _record_shot with exact same ShotInfo -> no second increment
    pipe._record_shot(res.board_view, [], res.shot, res.verdict)
    assert game.score_player1 == 1 and len(game.shots) == 1


def test_replay_camera_video_roundtrip_and_accuracy_benchmark(tmp_path):
    """
    Creates an actual .avi clip in tmp_path containing multi-shot carrom gameplay
    (fast shot + own pocket, hand occlusion / repositioning, opponent pocket, foul R001),
    replays it via ReplayCamera, and verifies exact Phase 7 metrics.
    """
    game, pipe, _ = _make_pipeline(tmp_path, starting="player1")
    frames = []
    # Shot 1: Aarushi (P1, Black) pockets 1 black coin into top-left pocket
    for _ in range(4):
        frames.append(make_board(striker=(300, 520), coins=[("black", (140, 140)), ("white", (420, 420))]))
    for sxy, c in [
        ((250, 440), [("black", (100, 100)), ("white", (420, 420))]),
        ((195, 345), [("black", (62, 62)), ("white", (420, 420))]),
        ((165, 275), [("white", (420, 420))]),
    ]:
        frames.append(make_board(striker=sxy, coins=c))
    for _ in range(6):
        frames.append(make_board(striker=(165, 270), coins=[("white", (420, 420))]))

    # Shot 2: Aarushi clean miss -> turn switches to DEEKSHA (player2)
    for _ in range(4):
        frames.append(make_board(striker=(300, 520), coins=[("white", (420, 420))]))
    for sxy in [(300, 450), (300, 380), (300, 310)]:
        frames.append(make_board(striker=sxy, coins=[("white", (420, 420))]))
    for _ in range(6):
        frames.append(make_board(striker=(300, 305), coins=[("white", (420, 420))]))

    # Shot 3: DEEKSHA (P2, White) fast shot pockets white coin into bottom-right pocket
    for _ in range(4):
        frames.append(make_board(striker=(300, 80), coins=[("white", (420, 420))]))
    for sxy, c in [
        ((330, 155), [("white", (465, 465))]),
        ((370, 240), [("white", (515, 515))]),
        ((400, 300), [("white", (546, 546))]),
        ((400, 305), []),
    ]:
        frames.append(make_board(striker=sxy, coins=c))
    for _ in range(6):
        frames.append(make_board(striker=(400, 305), coins=[]))

    # Write & load actual video via ReplayCamera (tests real OpenCV VideoWriter/VideoCapture path)
    vid_path = tmp_path / "carrom_replay.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (600, 600))
    for f in frames:
        writer.write(f)
    writer.release()

    cam = ReplayCamera(vid_path)
    assert cam.start()
    loaded = []
    while True:
        batch = cam.read_pending_frames(max_batch=8)
        if not batch:
            break
        loaded.extend(batch)
    cam.release()
    assert len(loaded) == len(frames)

    expected = [
        ExpectedShot(shooter="player1", verdict=RESULT_VALID, pocketed_coins=["black"], score_p1_after=1, score_p2_after=0, next_turn="player1"),
        ExpectedShot(shooter="player1", verdict=RESULT_VALID, pocketed_coins=[], score_p1_after=1, score_p2_after=0, next_turn="player2"),
        ExpectedShot(shooter="player2", verdict=RESULT_VALID, pocketed_coins=["white"], score_p1_after=1, score_p2_after=1, next_turn="player2"),
    ]
    report = evaluate_replay_sequence(pipe, loaded, expected_shots=expected, already_warped=True)
    assert report["shots_detected"] == 3
    assert report["shooter_accuracy"] == 1.0
    assert report["verdict_accuracy"] == 1.0
    assert report["score_accuracy"] == 1.0
    assert report["turn_accuracy"] == 1.0
    assert report["pocket_precision"] == 1.0
    assert report["pocket_recall"] == 1.0


def test_fast_striker_pocket_r001_detected_via_trajectory(tmp_path):
    """Fast striker heading into top-right pocket (>67.5px before pocket mask) triggers R001 foul."""
    game, pipe, _ = _make_pipeline(tmp_path, starting="player2")
    for _ in range(4):
        pipe.process_board_view(make_board(striker=(320, 80), coins=[]))
    for sxy in [(395, 70), (470, 60), (538, 50)]:
        pipe.process_board_view(make_board(striker=sxy, coins=[]))
    res = None
    for _ in range(6):
        out = pipe.process_board_view(make_board(striker=None, coins=[]))
        res = out if out.shot is not None else res
    assert res is not None
    assert res.verdict.result == RESULT_FOUL
    assert res.verdict.primary_rule_id == "R001"
    assert game.total_fouls if hasattr(game, "total_fouls") else len(game.fouls) == 1
    assert game.current_turn == "player1"

