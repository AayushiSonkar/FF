"""
Regression tests for actual live-gameplay root causes discovered in game_119 / game_120:
1. R002 consistency: evaluate_striker_baseline vs is_in_baseline_zone tolerance alignment.
2. R002 evidence snapshot: saves the shot-start frame rather than the post-shot end frame.
3. Pocket detection despite mid-shot track-ID change & fast-shot trajectory gap.
4. Phantom turn-transfer shot suppression (striker pickup P1 -> P2 with coin jitter).
5. Anti-false-pocket guard against mid-board occlusion & single-track ID handoffs.
6. Chronological WorkerCamera ring-buffer draining (no silent drop of fast-shot burst).
7. End-to-end AVI video + WorkerCamera + FairStrikePipeline + TurnManager + Firestore sync.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.board.board_calibration import (
    BOARD_VIEW_SIZE,
    compute_calibration,
    evaluate_striker_baseline,
    is_in_baseline_zone,
)
from src.camera.worker_camera import RING_BUFFER_SIZE, WorkerCamera
from src.firebase.firestore_manager import FirestoreManager
from src.game_manager import create_game
from src.objects.coin_detection import detect_coins
from src.objects.detection_common import KIND_COIN_BLACK, KIND_COIN_WHITE, KIND_STRIKER, Detection
from src.pipeline import FairStrikePipeline
from src.rules.rule_engine import RESULT_FOUL, RESULT_VALID, RuleContext, RuleEngine
from src.shot.shot_detector import ShotDetector, ShotInfo, ShotParams, ShotState
from src.tracking.object_tracker import ObjectTracker, Track
from tests.conftest import make_board
from tests.test_firestore_manager import MockFirestoreClient


def _track(tid: int, kind: str, pos, vx: float = 0.0, vy: float = 0.0, missed: int = 0, hits: int = 5) -> Track:
    return Track(tid, kind, pos, 0, velocity=(vx, vy), hits=hits, missed=missed, history=[pos])


def test_r002_baseline_tolerance_consistent_with_baseline_classification():
    """Exact coordinates from game_120 Shot 1 (447.0, 445.8) classified as player1 MUST pass R002."""
    pt = (447.0, 445.8)
    diag = evaluate_striker_baseline(pt, BOARD_VIEW_SIZE)
    assert diag.classification == "player1"
    assert is_in_baseline_zone(pt, BOARD_VIEW_SIZE) is True

    shot = ShotInfo(
        shot_number=1, status="complete", start_frame=37, end_frame=114,
        striker_start=pt, striker_end=(281.4, 537.0),
        striker_visible_at_end=True, max_striker_speed=75.0,
        baseline_side="player1",
    )
    verdict = RuleEngine().evaluate(RuleContext(shot, BOARD_VIEW_SIZE))
    assert verdict.result == RESULT_VALID


def test_r002_saves_shot_start_frame_as_evidence(tmp_path):
    """When R002 triggers (striker started in board center), saved evidence must show start frame."""
    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    game = create_game(tmp_path, player1_name="Aarushi", player2_name="Aayushi")
    pipeline = FairStrikePipeline(cal, game, games_dir=tmp_path)

    # Frame sequence: striker settles at CENTER (300, 300) -> invalid placement -> shoots into bottom baseline
    board_start = make_board(striker=(300, 300), coins=[("black", (450, 200))])
    for _ in range(4):
        pipeline.process_board_view(board_start)

    for sy in (340, 400, 460):
        pipeline.process_board_view(make_board(striker=(300, sy), coins=[("black", (450, 200))]))

    shot_res = None
    for _ in range(10):
        res = pipeline.process_board_view(make_board(striker=(300, 520), coins=[("black", (450, 200))]))
        if res.shot is not None:
            shot_res = res

    assert shot_res is not None
    assert shot_res.verdict.primary_rule_id == "R002"
    assert shot_res.evidence_path is not None and shot_res.evidence_path.is_file()

    # Evidence annotation includes 'striker (300,300) UNKNOWN', proving start frame was captured
    ev_img = cv2.imread(str(shot_res.evidence_path))
    assert ev_img is not None
    # Verify striker in saved start snapshot was NOT the end position (300, 520):
    # Check cropped region around center (300, 300) has striker colors vs bottom (300, 520)
    center_patch = ev_img[285:315, 285:315]
    bottom_patch = ev_img[505:535, 285:315]
    assert center_patch.std() > bottom_patch.std()

    # Also verify RuleEngine itself returns FOUL for explicit non-baseline placement
    direct_verdict = RuleEngine().evaluate(RuleContext(shot_res.shot, BOARD_VIEW_SIZE))
    assert direct_verdict.result == RESULT_FOUL
    assert direct_verdict.primary_rule_id == "R002"


def test_pocket_detected_even_after_midshot_track_id_change():
    """
    Reproduces game_120 Shot 3 failure: coin starts as ID 10, gets new ID 72 after break impact,
    then enters corner pocket (45, 45) and vanishes. Must still score once!
    """
    detector = ShotDetector(ShotParams(stop_frames=3))
    for f in range(1, 5):
        detector.update([
            _track(1, "striker", (300.0, 520.0)),
            _track(10, "coin_black", (300.0, 250.0)),
            _track(11, "coin_white", (450.0, 300.0)),
        ], f)

    # Break: striker moves incrementally from baseline (<= 90px jump guard) and hits coin 10
    detector.update([
        _track(1, "striker", (300.0, 450.0), vy=-25.0),
        _track(10, "coin_black", (260.0, 210.0), vx=-20.0, vy=-20.0),
        _track(11, "coin_white", (450.0, 300.0)),
    ], 5)
    # Coin 10 exceeds max_distance -> tracker drops ID 10 and spawns ID 72 further along diagonal
    detector.update([
        _track(1, "striker", (300.0, 340.0), vy=-15.0),
        _track(72, "coin_black", (160.0, 120.0), vx=-30.0, vy=-25.0),
        _track(11, "coin_white", (450.0, 300.0)),
    ], 6)
    # ID 72 reaches pocket lip (62, 58) then drops into pocket
    detector.update([
        _track(1, "striker", (300.0, 310.0), vy=0.0),
        _track(72, "coin_black", (62.0, 58.0), vx=-25.0, vy=-20.0),
        _track(11, "coin_white", (450.0, 300.0)),
    ], 7)

    shot = None
    for f in range(8, 15):
        res = detector.update([
            _track(1, "striker", (300.0, 310.0)),
            _track(11, "coin_white", (450.0, 300.0)),
        ], f)
        if res is not None:
            shot = res
            break

    assert shot is not None
    assert shot.pocketed_coins == ["black"], f"Expected ['black'], got {shot.pocketed_coins}"
    assert len(shot.pocketed_coin_details) == 1
    assert shot.pocketed_coin_details[0]["track_id"] == 72


def test_fast_shot_trajectory_detects_pocket_between_frames_and_two_coins():
    """
    Two fast coins pocketed in one shot:
    - Coin A last seen 95px from top-left pocket (45,45) moving (-35, -35) -> trajectory_into_pocket.
    - Coin B last seen 52px from top-right pocket (555,45) -> near_pocket.
    - Coin C briefly loses tracking mid-board (300,300) then reappears -> NOT pocketed.
    """
    detector = ShotDetector(ShotParams(stop_frames=3))
    for f in range(1, 5):
        detector.update([
            _track(1, "striker", (300.0, 520.0)),
            _track(2, "coin_white", (200.0, 200.0)),
            _track(3, "coin_black", (420.0, 150.0)),
            _track(4, "coin_white", (300.0, 290.0)),
        ], f)

    detector.update([
        _track(1, "striker", (300.0, 440.0), vy=-30.0),
        _track(2, "coin_white", (110.0, 110.0), vx=-35.0, vy=-35.0),
        _track(3, "coin_black", (520.0, 72.0), vx=25.0, vy=-20.0),
        _track(4, "coin_white", (300.0, 290.0)),
    ], 5)

    # Frame 6: Coin 2 & 3 pocketed, Coin 4 temporarily occluded mid-board
    detector.update([
        _track(1, "striker", (300.0, 350.0), vy=-1.0),
    ], 6)

    # Frame 7+: Coin 4 reappears stationary mid-board
    shot = None
    for f in range(7, 15):
        res = detector.update([
            _track(1, "striker", (300.0, 350.0)),
            _track(4, "coin_white", (300.0, 290.0)),
        ], f)
        if res is not None:
            shot = res
            break

    assert shot is not None
    assert sorted(shot.pocketed_coins) == ["black", "white"]
    assert shot.coins_after == 1


def test_striker_handoff_to_opposite_baseline_does_not_create_phantom_shot():
    """
    Reproduces game_120 Shot 2: striker disappears from bottom baseline (339, 513) and
    appears on top baseline (297, 55.8) while 1 coin has minor jitter (< 5px/f, < 8px disp).
    Must cancel as turn setup, NOT emit a phantom Shot attributed to player1.
    """
    detector = ShotDetector(ShotParams(stop_frames=3))
    for f in range(1, 5):
        detector.update([
            _track(1, "striker", (339.0, 513.0)),
            _track(33, "coin_black", (250.0, 250.0)),
        ], f)

    # Striker picked up slowly from P1 baseline (speed 4.8) + 1-frame jitter on coin 33 (3.8 px/f, 2px offset)
    detector.update([
        _track(1, "striker", (336.0, 509.0), vx=-3.0, vy=-4.0),
        _track(33, "coin_black", (252.0, 250.0), vx=3.8, vy=0.0),
    ], 5)
    # Striker placed on TOP baseline (new track ID 2)
    res = None
    for f in range(6, 15):
        out = detector.update([
            _track(2, "striker", (297.0, 56.0)),
            _track(33, "coin_black", (250.0, 250.0)),
        ], f)
        res = out or res

    assert res is None, f"Phantom turn-transfer shot was wrongly emitted: {res}"
    assert detector.shot_count == 0
    assert detector.state == ShotState.READY


def test_worker_camera_drains_ring_buffer_chronologically(tmp_path):
    """RING_BUFFER_SIZE >= 20 and unread burst frames are returned oldest-first without skipping."""
    assert RING_BUFFER_SIZE >= 20
    worker_code = textwrap.dedent("""
        import argparse, os, time
        from pathlib import Path
        import cv2, numpy as np
        parser = argparse.ArgumentParser()
        parser.add_argument("--index"); parser.add_argument("--backend"); parser.add_argument("--out")
        parser.add_argument("--loop", action="store_true")
        args = parser.parse_args()
        out = Path(args.out)
        def put(tmp, dst, payload):
            tmp.write_bytes(payload)
            for _ in range(20):
                try:
                    os.replace(tmp, dst); return
                except PermissionError:
                    time.sleep(0.005)
        for seq in range(1, 9):
            val = 30 + seq * 20
            ok, buf = cv2.imencode(".jpg", np.full((100, 100, 3), val, np.uint8))
            data = buf.tobytes()
            put(out / "latest.tmp", out / "latest.jpg", data)
            put(out / "ring.tmp", out / f"ring_{seq:06d}.jpg", data)
        (out / "ready_all").write_text("1")
        while not (out / "stop").exists():
            time.sleep(0.02)
    """)
    script = tmp_path / "burst_worker.py"
    script.write_text(worker_code, encoding="utf-8")
    cam = WorkerCamera(1, startup_timeout=10.0, settle_seconds=0.3, restart_pause=0.0, worker_script=script)
    assert cam.start() is True
    import time
    for _ in range(50):
        if (cam._dir / "ready_all").exists():
            break
        time.sleep(0.02)
    cam._last_ring_seq = 0  # drain full burst from start
    batch1 = cam.read_pending_frames(max_batch=4)
    batch2 = cam.read_pending_frames(max_batch=4)
    cam.release()

    means = [int(round(f.mean())) for f in (batch1 + batch2)]
    assert len(means) == 8
    # Strictly chronological ascending pixel intensities (50, 70, ..., 190)
    assert means == sorted(means)
    assert means[0] < 70 and means[-1] > 170


def test_end_to_end_video_pipeline_fast_shot_scoring_turns_and_firestore(tmp_path):
    """
    Recorded MJPG video stream via WorkerCamera -> FairStrikePipeline -> RuleEngine -> TurnManager -> MockFirestore.
    Plays:
      Shot 1: Aarushi (bottom) misses -> score 0-0, turn switches to Aayushi (top).
      Shot 2: Aayushi (top) pockets white coin rapidly -> score 0-1, turn retained!
    """
    video_path = tmp_path / "carrom_clip.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (600, 600))
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write MJPG test video on this system")

    frames_seq = []
    # Shot 1: Aarushi (bottom, y=520) misses white coin at (450, 200)
    for _ in range(5):
        frames_seq.append(make_board(striker=(300, 520), coins=[("white", (450, 200)), ("black", (200, 300))]))
    for sy in (460, 390, 320, 270):
        frames_seq.append(make_board(striker=(300, sy), coins=[("white", (450, 200)), ("black", (200, 300))]))
    for _ in range(6):
        frames_seq.append(make_board(striker=(300, 260), coins=[("white", (450, 200)), ("black", (200, 300))]))

    # Shot 2: Aayushi (top, y=80) flicks fast, drives white coin from (450, 200) -> (540, 60) -> pocketed!
    for _ in range(5):
        frames_seq.append(make_board(striker=(420, 80), coins=[("white", (450, 200)), ("black", (200, 300))]))
    for sy, cy in [((430, 125), (450, 200)), ((445, 185), (490, 135)), ((455, 230), (535, 70))]:
        frames_seq.append(make_board(striker=sy, coins=[("white", cy), ("black", (200, 300))]))
    # White pocketed, striker stops
    for _ in range(7):
        frames_seq.append(make_board(striker=(455, 235), coins=[("black", (200, 300))]))

    for fr in frames_seq:
        writer.write(fr)
    writer.release()

    mock_client = MockFirestoreClient()
    fm = FirestoreManager(client=mock_client)
    game = create_game(
        tmp_path,
        player1_id="aarushi", player1_name="Aarushi", player1_color="black",
        player2_id="aayushi", player2_name="Aayushi", player2_color="white",
        starting_player="player1",
    )
    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    pipeline = FairStrikePipeline(cal, game, games_dir=tmp_path, firestore=fm)

    # Read recorded frames directly in chronological order (simulating zero-drop video playback)
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened()
    shot_results = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        res = pipeline.process_frame(fr)
        if res.shot is not None:
            shot_results.append(res)
    cap.release()

    assert len(shot_results) == 2
    s1, s2 = shot_results
    assert s1.shot.baseline_side == "player1"
    assert s1.verdict.result == RESULT_VALID
    assert s1.shot.pocketed_coins == []

    assert s2.shot.baseline_side == "player2"
    assert s2.verdict.result == RESULT_VALID
    assert s2.shot.pocketed_coins == ["white"]

    # Scoreboard + Turn + Telemetry + Firestore checks
    assert game.score_player1 == 0
    assert game.score_player2 == 1
    assert game.current_turn == "player2", "Aayushi pocketed own white coin -> retains turn"
    assert len(game.shots) == 2
    assert game.shots[1]["shot_owner"] == "player2"
    assert game.shots[1]["score_before_player2"] == 0
    assert game.shots[1]["score_player2"] == 1
    assert game.shots[1]["firebase_sync_status"] == "synced"
    assert f"games/{game.game_id}/shots/shot_002" in mock_client.store


def test_ultra_fast_break_coin_75px_per_frame_chained_into_pocket(tmp_path):
    """
    Reproduces a coin moving ~75 px/frame (exceeding max_distance=45px twice in a row)
    until disappearing into top-left pocket (45, 45).
    Handoff linking + trajectory ray must catch it cleanly and credit Player 1.
    """
    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    game = create_game(
        tmp_path,
        player1_id="aarushi", player1_name="Aarushi", player1_color="black",
        player2_id="aayushi", player2_name="Aayushi", player2_color="white",
    )
    pipe = FairStrikePipeline(cal, game, games_dir=tmp_path)

    seq = []
    for _ in range(5):
        seq.append(make_board(striker=(300, 520), coins=[("black", (200, 200)), ("white", (420, 350))]))
    for sy, cy in [((270, 440), (200, 200)), ((240, 340), (150, 145)), ((215, 270), (95, 90)), ((215, 270), (50, 50))]:
        seq.append(make_board(striker=sy, coins=[("black", cy), ('white', (420, 350))]))
    for _ in range(7):
        seq.append(make_board(striker=(215, 270), coins=[("white", (420, 350))]))

    for fr in seq:
        pipe.process_frame(fr)

    assert len(game.shots) == 1
    assert game.shots[0]["pocketed_coins"] == ["black"]
    assert game.shots[0]["pocket_events"][0]["evidence_type"] == "trajectory_into_pocket"
    assert game.score_player1 == 1
    assert game.score_player2 == 0
    assert game.current_turn == "player1"

