"""UNIT TEST: board calibration geometry, board detection (synthetic), manual selection, capture I/O."""

import cv2
import numpy as np
import pytest

from src.board import board_capture, board_selection
from src.board.board_calibration import (
    BOARD_VIEW_SIZE,
    compute_calibration,
    is_in_baseline_zone,
    order_corners,
    pocket_centers,
    pocket_radius,
)
from src.board.board_detection import detect_board

QUAD = np.array([[120, 60], [520, 80], [540, 430], [100, 410]], dtype=np.float32)
BOARD_BGR = (170, 210, 235)


def make_scene(with_red_panel=False):
    frame = np.full((480, 640, 3), (40, 40, 40), np.uint8)
    if with_red_panel:
        outer = np.array([[90, 30], [550, 50], [575, 460], [70, 440]], dtype=np.int32)
        cv2.fillConvexPoly(frame, outer, (40, 40, 170))
    cv2.fillConvexPoly(frame, QUAD.astype(np.int32), BOARD_BGR)
    return frame


def corner_error(found):
    return float(np.max(np.linalg.norm(order_corners(found) - order_corners(QUAD), axis=1)))


def test_order_corners_any_input_order():
    shuffled = QUAD[[2, 0, 3, 1]]
    assert np.allclose(order_corners(shuffled), order_corners(QUAD))
    ordered = order_corners(shuffled)
    assert np.allclose(ordered[0], QUAD[0]) and np.allclose(ordered[2], QUAD[2])


def test_calibration_warp_shape_and_roundtrip():
    calib = compute_calibration(QUAD)
    frame = make_scene()
    assert calib.warp(frame).shape == (BOARD_VIEW_SIZE, BOARD_VIEW_SIZE, 3)
    board_point = calib.to_board((320, 250))
    back = calib.to_frame(board_point)
    assert abs(back[0] - 320) < 0.5 and abs(back[1] - 250) < 0.5


def test_calibration_corners_map_to_board_corners():
    calib = compute_calibration(QUAD)
    x, y = calib.to_board(tuple(order_corners(QUAD)[2]))
    assert abs(x - (BOARD_VIEW_SIZE - 1)) < 1 and abs(y - (BOARD_VIEW_SIZE - 1)) < 1


def test_calibration_rejects_degenerate_corners():
    with pytest.raises(ValueError):
        compute_calibration([[0, 0], [10, 0], [10, 10], [0, 10]])  # area is far too small


def test_pockets_and_baseline_zone():
    pockets = pocket_centers()
    assert len(pockets) == 4 and pocket_radius() > 0
    assert is_in_baseline_zone((300, 520))       # bottom baseline
    assert not is_in_baseline_zone((300, 300))   # centre of the board
    assert not is_in_baseline_zone((20, 520))    # close to a pocket corner


def test_detect_board_simple_scene():
    result = detect_board(make_scene())
    assert result.found
    assert corner_error(result.corners) < 12
    assert 0.0 < result.confidence <= 1.0


def test_detect_board_prefers_inner_board_over_red_panel():
    result = detect_board(make_scene(with_red_panel=True))
    assert result.found
    assert corner_error(result.corners) < 15


def test_detect_board_rejects_a_red_panel_without_a_wood_board():
    frame = np.full((480, 640, 3), (40, 40, 40), np.uint8)
    panel = np.array([[90, 30], [550, 50], [575, 460], [70, 440]], dtype=np.int32)
    cv2.fillConvexPoly(frame, panel, (40, 40, 170))
    result = detect_board(frame)
    assert not result.found and result.corners is None


def test_detect_board_blank_frame_not_found():
    result = detect_board(np.full((480, 640, 3), 90, np.uint8))
    assert not result.found and result.corners is None


def test_detect_board_empty_input():
    assert not detect_board(None).found


def test_validate_corners_ok_and_errors():
    ordered = board_selection.validate_corners(QUAD[[1, 2, 3, 0]], (480, 640, 3))
    assert np.allclose(ordered, order_corners(QUAD))
    with pytest.raises(ValueError):
        board_selection.validate_corners([[0, 0], [1, 1]], (480, 640, 3))
    with pytest.raises(ValueError):
        board_selection.validate_corners([[0, 0], [900, 0], [900, 400], [0, 400]], (480, 640, 3))


def test_corners_save_and_load(tmp_path):
    path = board_selection.save_corners("game_001", QUAD, games_dir=tmp_path)
    assert path.is_file()
    loaded = board_selection.load_corners("game_001", games_dir=tmp_path)
    assert np.allclose(loaded, order_corners(QUAD))
    assert board_selection.load_corners("game_999", games_dir=tmp_path) is None


def test_draw_corners_preview_returns_copy():
    frame = make_scene()
    preview = board_selection.draw_corners_preview(frame, QUAD)
    assert preview.shape == frame.shape and not np.array_equal(preview, frame)


def test_capture_save_and_load_image(tmp_path):
    frame = make_scene()
    path = board_capture.save_board_frame(frame, "game_001", games_dir=tmp_path)
    assert path == tmp_path / "game_001" / "board_frame.jpg" and path.is_file()
    assert board_capture.load_image(path).shape == frame.shape
    with pytest.raises(board_capture.FrameCaptureError):
        board_capture.load_image(tmp_path / "missing.jpg")


def test_calibration_save_and_load_roundtrip(tmp_path):
    board_selection.save_corners("game_001", QUAD, games_dir=tmp_path)
    loaded = board_selection.load_calibration("game_001", games_dir=tmp_path)
    assert loaded is not None
    assert np.allclose(loaded.matrix, compute_calibration(QUAD).matrix, atol=1e-4)
    assert loaded.warp(make_scene()).shape == (BOARD_VIEW_SIZE, BOARD_VIEW_SIZE, 3)


def test_load_calibration_handles_missing_and_invalid_files(tmp_path):
    assert board_selection.load_calibration("game_404", games_dir=tmp_path) is None
    path = board_selection.corners_path("game_002", tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text('{"corners": [[0,0],[1,0],[1,1],[0,1]]}', encoding="utf-8")  # far too small
    assert board_selection.load_calibration("game_002", games_dir=tmp_path) is None
