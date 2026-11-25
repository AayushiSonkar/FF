"""Tests for board detection improvements, debug visualization, and pipeline gating."""

import cv2
import numpy as np
import pytest

from src.board.board_calibration import compute_calibration
from src.board.board_detection import (
    BoardDetection,
    detect_board,
    draw_board_detection_debug,
)
from src.board.board_validator import validate_board_view
from src.game_manager import create_game
from src.pipeline import FairStrikePipeline
from src.shot.shot_detector import ShotState

from tests.test_board import make_scene, QUAD


def test_board_detection_returns_debug_info_and_draws_debug():
    frame = make_scene(with_red_panel=True)
    res = detect_board(frame)
    assert res.found
    assert res.corners is not None
    assert res.debug_info is not None
    assert "all_candidates" in res.debug_info

    debug_img = draw_board_detection_debug(frame, res)
    assert debug_img.shape == frame.shape
    assert not np.array_equal(debug_img, frame)


def test_board_detection_negative_debug():
    blank = np.full((480, 640, 3), 40, dtype=np.uint8)
    res = detect_board(blank)
    assert not res.found
    assert res.corners is None

    debug_img = draw_board_detection_debug(blank, res)
    assert debug_img.shape == blank.shape


def test_board_validator_accepts_real_screen_calibrated_board():
    # Simulates real digital board with wood colour and texture/lines
    board = np.full((600, 600, 3), (170, 210, 235), dtype=np.uint8)
    # Add dark baseline lines and center circle to create real board texture
    cv2.line(board, (80, 100), (520, 100), (30, 30, 30), 3)
    cv2.line(board, (80, 500), (520, 500), (30, 30, 30), 3)
    cv2.circle(board, (300, 300), 50, (30, 30, 30), 3)

    val = validate_board_view(board)
    assert val.valid
    assert val.confidence >= 0.60


def test_board_validator_rejects_empty_and_uniform_non_board():
    assert not validate_board_view(None).valid
    assert not validate_board_view(np.zeros((600, 600, 3), dtype=np.uint8)).valid
    assert not validate_board_view(np.full((600, 600, 3), 255, dtype=np.uint8)).valid


def test_pipeline_gates_shot_detector_when_board_view_invalid(tmp_path):
    game = create_game(tmp_path)
    calib = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
    pipeline = FairStrikePipeline(calib, game, games_dir=tmp_path)

    # Force shot detector into motion state artificially
    pipeline.shot_detector.state = ShotState.OBJECTS_MOVING

    # Process an invalid / blank board view
    invalid_board = np.zeros((600, 600, 3), dtype=np.uint8)
    res = pipeline.process_board_view(invalid_board)

    # 1. Board detection must be FAIL
    assert res.board_valid is False
    assert res.live_state.value == "BOARD_NOT_DETECTED"

    # 2. Shot detector must be reset to READY, not left in OBJECTS_MOVING
    assert pipeline.shot_detector.state == ShotState.READY
    assert res.state == ShotState.READY.value

    # 3. No spurious shot or foul generated
    assert res.shot is None
    assert res.verdict is None
    assert len(game.shots) == 0
    assert len(game.fouls) == 0
