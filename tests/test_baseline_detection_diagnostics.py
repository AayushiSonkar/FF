from pathlib import Path
import cv2
import numpy as np
import pytest

from src.board.board_calibration import (
    BOARD_VIEW_SIZE,
    BaselineDiagnostic,
    evaluate_striker_baseline,
    get_striker_baseline_side,
    is_in_baseline_zone,
)
from src.pipeline import FairStrikePipeline, FrameResult, LiveUmpireState
from src.game_manager import GameRecord


def test_striker_on_bottom_baseline_returns_player1():
    """Verify that points on the bottom baseline (outer, center, inner) map to player1."""
    bottom_points = [
        (300, 520),  # typical test point
        (300, 500),  # baseline center line (mean observed on digital board)
        (300, 480),  # inner baseline line
        (200, 495),  # left of center on baseline
        (450, 510),  # right of center on baseline
        (100, 500),  # on left baseline circle
        (500, 500),  # on right baseline circle
    ]
    for pt in bottom_points:
        side = get_striker_baseline_side(pt, BOARD_VIEW_SIZE)
        assert side == "player1", f"Expected 'player1' for {pt}, got '{side}'"

        diag = evaluate_striker_baseline(pt, BOARD_VIEW_SIZE)
        assert diag.classification == "player1"
        assert diag.dist_to_bottom_px == 0.0, f"Distance to bottom should be 0.0 for {pt}"
        assert diag.dist_to_top_px > 300.0, f"Distance to top should be large for {pt}"
        assert diag.confidence >= 0.65, f"Confidence should be >= 0.65 for {pt}"


def test_striker_on_top_baseline_returns_player2():
    """Verify that points on the top baseline (outer, center, inner) map to player2."""
    top_points = [
        (300, 80),   # typical test point
        (300, 100),  # baseline center line (mean observed on digital board)
        (300, 120),  # inner baseline line
        (200, 105),  # left of center on baseline
        (450, 90),   # right of center on baseline
        (100, 100),  # on left baseline circle
        (500, 100),  # on right baseline circle
    ]
    for pt in top_points:
        side = get_striker_baseline_side(pt, BOARD_VIEW_SIZE)
        assert side == "player2", f"Expected 'player2' for {pt}, got '{side}'"

        diag = evaluate_striker_baseline(pt, BOARD_VIEW_SIZE)
        assert diag.classification == "player2"
        assert diag.dist_to_top_px == 0.0, f"Distance to top should be 0.0 for {pt}"
        assert diag.dist_to_bottom_px > 300.0, f"Distance to bottom should be large for {pt}"
        assert diag.confidence >= 0.65, f"Confidence should be >= 0.65 for {pt}"


def test_striker_in_centre_returns_unknown():
    """Verify that points in the center playing area are classified as UNKNOWN."""
    centre_points = [
        (300, 300),  # exact center
        (300, 250),  # center-top field
        (300, 350),  # center-bottom field
        (200, 300),  # center-left
        (400, 300),  # center-right
        (300, 200),  # midway between center and top
        (300, 400),  # midway between center and bottom
    ]
    for pt in centre_points:
        side = get_striker_baseline_side(pt, BOARD_VIEW_SIZE)
        assert side == "unknown", f"Expected 'unknown' for center point {pt}, got '{side}'"

        diag = evaluate_striker_baseline(pt, BOARD_VIEW_SIZE)
        assert diag.classification == "unknown"
        assert diag.confidence == 0.0
        assert diag.dist_to_top_px > 40.0
        assert diag.dist_to_bottom_px > 40.0


def test_striker_outside_baseline_returns_unknown():
    """Verify that points near pockets, frame edges, or left/right borders return UNKNOWN."""
    outside_points = [
        (20, 520),   # near bottom-left pocket
        (580, 500),  # near bottom-right pocket
        (20, 80),    # near top-left pocket
        (580, 80),   # near top-right pocket
        (300, 10),   # too close to top wooden border (< 30px)
        (300, 595),  # too close to bottom wooden border
        (100, 300),  # on left baseline (invalid for 2-player mode)
        (500, 300),  # on right baseline (invalid for 2-player mode)
    ]
    for pt in outside_points:
        side = get_striker_baseline_side(pt, BOARD_VIEW_SIZE)
        assert side == "unknown", f"Expected 'unknown' for outside point {pt}, got '{side}'"

        diag = evaluate_striker_baseline(pt, BOARD_VIEW_SIZE)
        assert diag.classification == "unknown"
        assert diag.confidence == 0.0


def test_baseline_diagnostic_structure_and_metrics():
    """Verify all 7 required diagnostic fields exist and have correct types."""
    diag = evaluate_striker_baseline((300.0, 500.0), BOARD_VIEW_SIZE)
    assert isinstance(diag, BaselineDiagnostic)
    assert diag.board_size == (600, 600)
    assert diag.striker_center == (300.0, 500.0)
    assert "x" in diag.top_baseline_roi and "y" in diag.top_baseline_roi
    assert "x" in diag.bottom_baseline_roi and "y" in diag.bottom_baseline_roi
    assert isinstance(diag.dist_to_top_px, float)
    assert isinstance(diag.dist_to_bottom_px, float)
    assert isinstance(diag.confidence, float)
    assert diag.classification == "player1"
    assert "Bottom Baseline" in diag.message


def test_missing_striker_diagnostic():
    """Verify behavior when striker is None."""
    diag = evaluate_striker_baseline(None, BOARD_VIEW_SIZE)
    assert diag.striker_center is None
    assert diag.classification == "unknown"
    assert diag.confidence == 0.0
    assert diag.dist_to_top_px == float("inf")
    assert diag.dist_to_bottom_px == float("inf")
    assert "not detected" in diag.message


def test_is_in_baseline_zone_consistency():
    """Verify is_in_baseline_zone is consistent with evaluate_striker_baseline."""
    assert is_in_baseline_zone((300, 500))  # bottom center
    assert is_in_baseline_zone((300, 100))  # top center
    assert not is_in_baseline_zone((300, 300))  # board center
    assert not is_in_baseline_zone((20, 520))  # pocket corner


def test_real_board_frame_empirical_verification():
    """Test using actual real-board frames stored in repository."""
    # Test on game_071 calibrated frame if present
    frame_path = Path("data/games/game_071/board_calibrated.jpg")
    if frame_path.exists():
        im = cv2.imread(str(frame_path))
        assert im.shape == (600, 600, 3)
        # In game_071, bottom baseline center is at y ~ 500
        diag_bottom = evaluate_striker_baseline((300, 500), im.shape[1])
        assert diag_bottom.classification == "player1"
        assert diag_bottom.dist_to_bottom_px == 0.0

        # In game_071, top baseline center is at y ~ 100
        diag_top = evaluate_striker_baseline((300, 100), im.shape[1])
        assert diag_top.classification == "player2"
        assert diag_top.dist_to_top_px == 0.0


def test_pipeline_frame_result_baseline_consistency_when_fsm_not_ready():
    """Verify that striker at (293.4, 552.6) reports player1 in FrameResult

    even when shot_detector is in OBJECTS_MOVING or STRIKER_MOVING.
    Resolves the bug where FrameResult reported UNKNOWN while diagnostics showed (293.4, 552.6).
    """
    from src.objects.detection_common import Detection, KIND_STRIKER
    from src.shot.shot_detector import ShotState

    # Synthetic board (wood texture 600x600)
    board = np.full((600, 600, 3), (120, 175, 220), dtype=np.uint8)
    # Draw dark pockets
    for px, py in [(45, 45), (555, 45), (45, 555), (555, 555)]:
        cv2.circle(board, (px, py), 22, (20, 20, 20), -1)

    from src.board.board_calibration import compute_calibration
    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    game = GameRecord("test_game", "2026-11-23T00:00:00Z", player1_name="Aarushi", player2_name="Aayushi")
    pipeline = FairStrikePipeline(cal, game=game)
    # Manual striker at (293.4, 552.6) - bottom baseline
    pipeline.manual_striker = Detection(KIND_STRIKER, (293.4, 552.6), 20.0, 0.91)

    # Force FSM into OBJECTS_MOVING state (as observed in user report)
    pipeline.shot_detector.state = ShotState.OBJECTS_MOVING

    result = pipeline.process_board_view(board)
    assert result.striker is not None
    assert result.striker.center == (293.4, 552.6)
    assert result.striker_baseline_side == "player1", (
        f"Expected striker_baseline_side 'player1', got '{result.striker_baseline_side}'"
    )
    assert result.baseline_diagnostic is not None
    assert result.baseline_diagnostic.classification == "player1"
    assert result.baseline_diagnostic.dist_to_bottom_px == 0.0


def test_pipeline_frame_result_top_baseline_and_center():
    """Verify top baseline striker -> player2, center -> unknown."""
    from src.objects.detection_common import Detection, KIND_STRIKER

    board = np.full((600, 600, 3), (120, 175, 220), dtype=np.uint8)
    for px, py in [(45, 45), (555, 45), (45, 555), (555, 555)]:
        cv2.circle(board, (px, py), 22, (20, 20, 20), -1)

    from src.board.board_calibration import compute_calibration
    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    game = GameRecord("test_game2", "2026-11-23T00:00:00Z", player1_name="Aarushi", player2_name="Aayushi")
    pipeline = FairStrikePipeline(cal, game=game)

    # Top baseline
    pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, 95.0), 20.0, 0.92)
    res_top = pipeline.process_board_view(board)
    assert res_top.striker_baseline_side == "player2"
    assert res_top.baseline_diagnostic.classification == "player2"
    assert res_top.baseline_diagnostic.dist_to_top_px == 0.0

    # Center of board
    pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, 300.0), 20.0, 0.90)
    res_center = pipeline.process_board_view(board)
    assert res_center.striker_baseline_side == "unknown"
    assert res_center.baseline_diagnostic.classification == "unknown"
    assert res_center.baseline_diagnostic.dist_to_top_px > 100.0
    assert res_center.baseline_diagnostic.dist_to_bottom_px > 100.0


def test_acceptance_1_striker_detected_bottom_baseline():
    """Acceptance Test 1: Striker detected on bottom baseline -> BOTTOM / P1."""
    from src.board.board_calibration import compute_calibration
    from src.objects.detection_common import Detection, KIND_STRIKER

    board = np.full((600, 600, 3), (120, 175, 220), dtype=np.uint8)
    for px, py in [(45, 45), (555, 45), (45, 555), (555, 555)]:
        cv2.circle(board, (px, py), 22, (20, 20, 20), -1)

    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    game = GameRecord("test_acc1", "2026-11-23T00:00:00Z", player1_name="Aarushi", player2_name="Aayushi")
    pipeline = FairStrikePipeline(cal, game=game)

    pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, 510.0), 21.0, 0.95)
    res = pipeline.process_board_view(board)

    assert res.striker_detected is True
    assert res.striker_coordinates == (300.0, 510.0)
    assert res.baseline_classification == "player1"
    assert res.striker_baseline_side == "player1"
    assert res.baseline_confidence >= 0.65
    assert res.live_state == LiveUmpireState.WAITING_FOR_SHOT


def test_acceptance_2_striker_detected_top_baseline():
    """Acceptance Test 2: Striker detected on top baseline -> TOP / P2."""
    from src.board.board_calibration import compute_calibration
    from src.objects.detection_common import Detection, KIND_STRIKER

    board = np.full((600, 600, 3), (120, 175, 220), dtype=np.uint8)
    for px, py in [(45, 45), (555, 45), (45, 555), (555, 555)]:
        cv2.circle(board, (px, py), 22, (20, 20, 20), -1)

    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    game = GameRecord("test_acc2", "2026-11-23T00:00:00Z", player1_name="Aarushi", player2_name="Aayushi")
    pipeline = FairStrikePipeline(cal, game=game)

    pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, 95.0), 21.0, 0.95)
    res = pipeline.process_board_view(board)

    assert res.striker_detected is True
    assert res.striker_coordinates == (300.0, 95.0)
    assert res.baseline_classification == "player2"
    assert res.striker_baseline_side == "player2"
    assert res.baseline_confidence >= 0.65


def test_acceptance_3_striker_absent_returns_not_detected_and_unknown():
    """Acceptance Test 3: Striker absent -> NOT_DETECTED and UNKNOWN."""
    from src.board.board_calibration import compute_calibration

    board = np.full((600, 600, 3), (120, 175, 220), dtype=np.uint8)
    for px, py in [(45, 45), (555, 45), (45, 555), (555, 555)]:
        cv2.circle(board, (px, py), 22, (20, 20, 20), -1)

    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    game = GameRecord("test_acc3", "2026-11-23T00:00:00Z", player1_name="Aarushi", player2_name="Aayushi")
    pipeline = FairStrikePipeline(cal, game=game)
    pipeline.manual_striker = None

    res = pipeline.process_board_view(board)

    assert res.striker is None
    assert res.striker_detected is False
    assert res.striker_coordinates is None
    assert res.striker_confidence == 0.0
    assert res.baseline_classification == "unknown"
    assert res.striker_baseline_side == "unknown"
    assert res.baseline_confidence == 0.0
    assert res.live_state == LiveUmpireState.STRIKER_NOT_DETECTED


def test_acceptance_4_confidence_zero_returns_no_successful_classification():
    """Acceptance Test 4: Confidence 0% (e.g. Frame #745 x=55.8, outside lateral bounds)

    must produce UNKNOWN and not a successful classification.
    """
    # Coordinates from user's Frame #745: x=55.8 (outside lateral ROI 72-528)
    diag = evaluate_striker_baseline((55.8, 120.0), BOARD_VIEW_SIZE)
    assert diag.classification == "unknown"
    assert diag.confidence == 0.0
    assert diag.dist_to_top_px > 0.0


def test_acceptance_5_new_frame_without_striker_previous_baseline_does_not_persist():
    """Acceptance Test 5: Frame N has striker on bottom baseline (player1).

    Frame N+1 has no striker.
    Verify that Frame N+1 does NOT retain player1, but becomes UNKNOWN.
    Resolves Frame #606 and Frame #1218 bug.
    """
    from src.board.board_calibration import compute_calibration
    from src.objects.detection_common import Detection, KIND_STRIKER

    board = np.full((600, 600, 3), (120, 175, 220), dtype=np.uint8)
    for px, py in [(45, 45), (555, 45), (45, 555), (555, 555)]:
        cv2.circle(board, (px, py), 22, (20, 20, 20), -1)

    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    game = GameRecord("test_acc5", "2026-11-23T00:00:00Z", player1_name="Aarushi", player2_name="Aayushi")
    pipeline = FairStrikePipeline(cal, game=game)

    # Frame 1: striker is present on bottom baseline
    pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, 510.0), 21.0, 0.95)
    res_f1 = pipeline.process_board_view(board)
    assert res_f1.striker_baseline_side == "player1"
    assert res_f1.baseline_classification == "player1"

    # Frame 2: striker is removed / not detected
    pipeline.manual_striker = None
    res_f2 = pipeline.process_board_view(board)
    assert res_f2.striker is None
    assert res_f2.striker_detected is False
    assert res_f2.striker_baseline_side == "unknown", (
        f"Frame 2 without striker must be 'unknown', got '{res_f2.striker_baseline_side}'"
    )
    assert res_f2.baseline_classification == "unknown"
    assert res_f2.baseline_confidence == 0.0
    assert res_f2.live_state == LiveUmpireState.STRIKER_NOT_DETECTED


def test_acceptance_6_shot_begins_correct_player_id_locked(tmp_path):
    """Acceptance Test 6: Shot begins -> correct player ID is locked based on baseline."""
    from src.game_manager import create_game
    from src.board.board_calibration import compute_calibration
    from src.objects.detection_common import Detection, KIND_STRIKER

    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    game = create_game(tmp_path, player1_name="Aarushi", player2_name="Aayushi")
    pipeline = FairStrikePipeline(cal, game, games_dir=tmp_path)

    board = np.full((600, 600, 3), (120, 175, 220), dtype=np.uint8)
    for px, py in [(45, 45), (555, 45), (45, 555), (555, 555)]:
        cv2.circle(board, (px, py), 22, (20, 20, 20), -1)

    # Settle on bottom baseline (player1)
    for _ in range(5):
        pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, 510.0), 21.0, 0.95)
        pipeline.process_board_view(board)

    assert pipeline.shot_detector._ready_baseline_side == "player1"

    # Move fast into board
    pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, 420.0), 21.0, 0.95)
    pipeline.process_board_view(board)

    # Locked baseline side must be player1
    assert pipeline.shot_detector._shot_baseline_side == "player1"


def test_acceptance_7_and_8_shot_event_and_foul_count(tmp_path):
    """Acceptance Tests 7 & 8:

    7. Shot completes -> Exactly one event is recorded in shots.
    8. Valid shot (no foul) -> Foul count remains unchanged.
    """
    from src.game_manager import create_game
    from src.board.board_calibration import compute_calibration
    from src.objects.detection_common import Detection, KIND_STRIKER

    cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    game = create_game(tmp_path, player1_name="Aarushi", player2_name="Aayushi")
    pipeline = FairStrikePipeline(cal, game, games_dir=tmp_path)

    board = np.full((600, 600, 3), (120, 175, 220), dtype=np.uint8)
    for px, py in [(45, 45), (555, 45), (45, 555), (555, 555)]:
        cv2.circle(board, (px, py), 22, (20, 20, 20), -1)

    initial_shots = len(game.shots)
    initial_fouls = len(game.fouls)

    # Settle striker on bottom baseline
    for _ in range(5):
        pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, 510.0), 21.0, 0.95)
        pipeline.process_board_view(board)

    # Flick striker
    for y in [450.0, 380.0, 320.0]:
        pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, y), 21.0, 0.95)
        pipeline.process_board_view(board)

    # Settle striker at rest (valid miss)
    shot_result = None
    for _ in range(12):
        pipeline.manual_striker = Detection(KIND_STRIKER, (300.0, 280.0), 21.0, 0.95)
        res = pipeline.process_board_view(board)
        if res.shot is not None:
            shot_result = res

    assert shot_result is not None, "Shot should complete after settling"
    # Exactly one shot recorded
    assert len(game.shots) == initial_shots + 1
    # Valid miss: no foul
    assert len(game.fouls) == initial_fouls


