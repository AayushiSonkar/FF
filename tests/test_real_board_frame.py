"""
REAL-IMAGE REGRESSION TEST (one real frame, NOT a statistical accuracy measurement).

The image is a real frame captured by the Vivo V25 (DroidCam) of the DIGITAL carrom board shown on the laptop screen
(640 x 480, game_014). The expected values below were read from this one image by eye, with tolerances.
They protect against regressions; they do not prove accuracy on other frames, lighting or boards.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.board.board_calibration import compute_calibration, order_corners, pocket_centers
from src.board.board_detection import detect_board
from src.objects.coin_detection import detect_coins
from src.objects.detection_common import KIND_COIN_BLACK, KIND_COIN_WHITE, KIND_QUEEN, distance
from src.objects.striker_detection import detect_striker

IMAGE = Path(__file__).parent / "data" / "real_board_frame_game014.png"
# Outer corners of the wooden board incl. the pocket brackets (TL, TR, BR, BL), read from the image.
EXPECTED_CORNERS = np.array([[265, 201], [415, 219], [395, 363], [250, 349]], dtype=np.float32)
CORNER_TOLERANCE_PX = 10


@pytest.fixture(scope="module")
def frame():
    image = cv2.imread(str(IMAGE))
    assert image is not None and image.shape == (480, 640, 3)
    return image


@pytest.fixture(scope="module")
def board(frame):
    return compute_calibration(detect_board(frame).corners).warp(frame)


def test_real_frame_board_detection_finds_the_four_corners(frame):
    result = detect_board(frame)
    assert result.found and result.corners is not None
    errors = np.linalg.norm(order_corners(result.corners) - EXPECTED_CORNERS, axis=1)
    assert errors.max() <= CORNER_TOLERANCE_PX, f"corner errors in px: {errors.round(1).tolist()}"


def test_real_frame_calibration_gives_a_square_top_down_board_with_pockets_in_the_corners(board):
    assert board.shape == (600, 600, 3)
    value = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)[:, :, 2]
    centre = value[270:330, 270:330].mean()  # the middle of the board is light wood
    for cx, cy in pocket_centers(600):
        patch = value[int(cy) - 8:int(cy) + 8, int(cx) - 8:int(cx) + 8]
        assert patch.mean() < centre - 60, f"no dark pocket near ({cx:.0f}, {cy:.0f}): {patch.mean():.0f} vs {centre:.0f}"


def test_real_frame_striker_is_the_ringed_disc_not_the_queen(board):
    striker = detect_striker(board).best
    assert striker is not None
    assert distance(striker.center, (499, 296)) <= 12
    queens = [c for c in detect_coins(board, exclude=[striker]).coins if c.kind == KIND_QUEEN]
    assert len(queens) == 1 and distance(queens[0].center, (222, 324)) <= 12


def test_real_frame_coin_counts_are_close_to_what_is_visible(board):
    striker = detect_striker(board).best
    coins = detect_coins(board, exclude=[striker]).coins
    black = [c for c in coins if c.kind == KIND_COIN_BLACK]
    white = [c for c in coins if c.kind == KIND_COIN_WHITE]
    # visible by eye: 9 dark (blue-grey) coins, 8 white coins, 1 queen
    assert len(black) >= 8 and len(black) <= 10
    assert len(white) >= 6 and len(white) <= 9
    assert len(coins) <= 19  # no flood of false detections from board markings
