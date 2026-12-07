"""
UNIT / PIPELINE TEST (synthetic + one real frame): calibration geometry,
orientation preservation, board_validator checks, and pipeline board-view gating.
"""

from pathlib import Path
import cv2
import numpy as np
import pytest

from src.board.board_calibration import compute_calibration, order_corners
from src.board.board_selection import load_calibration, save_corners
from src.board.board_validator import validate_board_view
from src.game_manager import create_game
from src.pipeline import FairStrikePipeline

REAL_FRAME = Path(__file__).parent / "data" / "real_board_frame_game014.png"
SHAPE = (480, 640, 3)
CORNERS = [(267, 199), (417, 219), (397, 364), (250, 347)]
GREEN = (60, 170, 60)
WOOD = (150, 190, 225)


def marker_frame():
    """640x480 green frame with a wooden board whose 4 corners carry different colours."""
    frame = np.full(SHAPE, GREEN, np.uint8)
    quad = np.array(CORNERS, np.int32)
    cv2.fillConvexPoly(frame, quad, WOOD)
    for (x, y), colour in zip(CORNERS, ((0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255))):
        cx, cy = int(x + (320 - x) * 0.08), int(y + (270 - y) * 0.08)
        cv2.circle(frame, (cx, cy), 7, colour, -1)
    return frame


@pytest.mark.parametrize("shift", [0, 1, 2, 3])
def test_calibrated_board_has_a_consistent_orientation_whatever_corner_order(shift):
    ordered = order_corners(CORNERS[shift:] + CORNERS[:shift])
    board = compute_calibration(ordered).warp(marker_frame())
    assert board.shape == (600, 600, 3) and board.std() > 1.0

    def centre_of(colour):
        mask = np.all(np.abs(board.astype(int) - np.array(colour)) < 40, axis=2)
        assert mask.sum() > 20
        ys, xs = np.nonzero(mask)
        return xs.mean(), ys.mean()

    red, blue, yellow, magenta = (centre_of(c) for c in ((0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255)))
    assert red[0] < 300 and red[1] < 300
    assert blue[0] > 300 and blue[1] < 300
    assert yellow[0] > 300 and yellow[1] > 300
    assert magenta[0] < 300 and magenta[1] > 300


def test_saved_calibration_loads_and_gives_the_same_calibrated_image(tmp_path):
    save_corners("game_001", CORNERS, games_dir=tmp_path)
    loaded = load_calibration("game_001", games_dir=tmp_path)
    frame = marker_frame()
    assert loaded is not None
    assert np.array_equal(loaded.warp(frame), compute_calibration(CORNERS).warp(frame))
    assert load_calibration("game_404", games_dir=tmp_path) is None


def test_blank_or_non_board_calibrated_image_fails_validation():
    assert not validate_board_view(np.zeros((600, 600, 3), np.uint8)).valid
    assert not validate_board_view(np.full((600, 600, 3), 250, np.uint8)).valid


@pytest.mark.skipif(not REAL_FRAME.exists(), reason="real frame fixture not available")
def test_real_frame_warps_to_valid_board_view():
    frame = cv2.imread(str(REAL_FRAME))
    cal = compute_calibration(CORNERS)
    assert validate_board_view(cal.warp(frame)).valid


def test_the_detectors_receive_the_calibrated_board_and_not_the_raw_frame(monkeypatch, tmp_path):
    import src.pipeline as pipeline_module

    seen = {}

    def spy_striker(board, *args, **kwargs):
        seen["striker"] = board.copy()
        return type("R", (), {"best": None})()

    def spy_coins(board, *args, **kwargs):
        seen["coins"] = board.copy()
        return type("C", (), {"coins": []})()

    monkeypatch.setattr(pipeline_module, "detect_striker", spy_striker)
    monkeypatch.setattr(pipeline_module, "detect_coins", spy_coins)
    calibration = compute_calibration(CORNERS)
    pipeline = FairStrikePipeline(calibration, create_game(tmp_path), games_dir=tmp_path)
    raw = marker_frame()
    pipeline.process_frame(raw)
    expected = calibration.warp(raw)
    assert seen["striker"].shape == (600, 600, 3) and seen["coins"].shape == (600, 600, 3)
    assert np.array_equal(seen["striker"], expected) and np.array_equal(seen["coins"], expected)
