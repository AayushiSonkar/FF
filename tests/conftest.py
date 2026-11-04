"""
Shared test helpers: synthetic (computer-generated) carrom board images.
No camera, no Firebase and no physical board are needed.
"""

import cv2
import numpy as np
import pytest

BOARD_COLOR = (170, 210, 235)  # beige (BGR)
COIN_COLORS = {
    "black": (25, 25, 25),
    "white": (245, 245, 245),
    "queen": (40, 40, 200),  # red (BGR)
}


def draw_coin(image, kind, center, radius=13):
    cv2.circle(image, (int(center[0]), int(center[1])), radius, COIN_COLORS[kind], -1)
    cv2.circle(image, (int(center[0]), int(center[1])), radius, (60, 60, 60), 1)


def draw_striker(image, center, radius=20):
    cv2.circle(image, (int(center[0]), int(center[1])), radius, (235, 235, 245), -1)
    cv2.circle(image, (int(center[0]), int(center[1])), radius, (50, 50, 50), 2)


def make_board(size=600, coins=(), striker=None):
    """coins = [(kind, (x, y)), ...], striker = (x, y) or None."""
    image = np.full((size, size, 3), BOARD_COLOR, np.uint8)
    for kind, center in coins:
        draw_coin(image, kind, center)
    if striker is not None:
        draw_striker(image, striker)
    return image


@pytest.fixture
def board_factory():
    return make_board


@pytest.fixture(autouse=True)
def _camera_tests_use_the_in_process_camera(monkeypatch):
    """The UI tests use fake in-process cameras. Real worker processes are tested in test_worker_camera.py."""
    monkeypatch.setenv("FAIRSTRIKE_CAMERA_MODE", "inprocess")
