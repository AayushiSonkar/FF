"""
FairStrike - board_capture.py
Save and load board frames (data/games/<game_id>/board_frame.jpg).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src import config
from src.camera.camera_manager import CameraManager


class FrameCaptureError(RuntimeError):
    """Raised when a frame cannot be captured or saved."""


def save_image(image: np.ndarray, path: Path) -> Path:
    """Save an image as JPG/PNG (the folder is created automatically)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise FrameCaptureError(f"Could not save the image: {path}")
    return path


def load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FrameCaptureError(f"Could not read the image: {path}")
    return image


def board_frame_path(game_id: str, games_dir: Optional[Path] = None) -> Path:
    base = games_dir or config.GAMES_DIR
    return base / game_id / config.BOARD_FRAME_FILENAME


def board_calibrated_path(game_id: str, games_dir: Optional[Path] = None) -> Path:
    base = games_dir or config.GAMES_DIR
    return base / game_id / config.BOARD_CALIBRATED_FILENAME


def save_board_frame(frame: np.ndarray, game_id: str, games_dir: Optional[Path] = None) -> Path:
    return save_image(frame, board_frame_path(game_id, games_dir))


def capture_board_frame(manager: CameraManager, game_id: str, games_dir: Optional[Path] = None) -> Path:
    """Read one frame from the camera and save it as board_frame.jpg."""
    frame = manager.read_frame()
    if frame is None:
        raise FrameCaptureError(manager.last_error or "No frame was received from the camera.")
    return save_board_frame(frame, game_id, games_dir)
