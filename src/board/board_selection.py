"""
FairStrike - board_selection.py
Numeric board-corner validation, geometry preview drawing, and JSON persistence.
Manual click / OpenCV window corner selection has been removed in favour of automatic calibration.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from src import config
from src.board.board_calibration import BOARD_VIEW_SIZE, BoardCalibration, compute_calibration, order_corners

CORNERS_FILENAME = "board_corners.json"
CORNER_LABELS = ["TL", "TR", "BR", "BL"]


def validate_corners(corners: Sequence[Sequence[float]], frame_shape: Sequence[int]) -> np.ndarray:
    """Validate 4 corners and return them ordered (TL, TR, BR, BL). Raises ValueError if invalid."""
    pts = np.asarray(corners, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError("Exactly 4 corners (x, y) are required.")
    height, width = frame_shape[:2]
    tolerance = 5
    if (pts[:, 0] < -tolerance).any() or (pts[:, 0] > width + tolerance).any() \
            or (pts[:, 1] < -tolerance).any() or (pts[:, 1] > height + tolerance).any():
        raise ValueError(f"A corner is outside the image (image size {width}x{height}).")
    ordered = order_corners(pts)
    if cv2.contourArea(ordered) < 1000:
        raise ValueError("The area formed by the corners is too small.")
    return ordered


def draw_corners_preview(frame: np.ndarray, corners: Sequence[Sequence[float]]) -> np.ndarray:
    """Draw the board outline and corner labels on a copy of the frame."""
    preview = frame.copy()
    pts = order_corners(corners).astype(np.int32)
    cv2.polylines(preview, [pts.reshape(-1, 1, 2)], True, (0, 255, 0), 2)
    for label, (x, y) in zip(CORNER_LABELS, pts):
        cv2.circle(preview, (int(x), int(y)), 6, (0, 0, 255), -1)
        cv2.putText(preview, label, (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return preview


def corners_path(game_id: str, games_dir: Optional[Path] = None) -> Path:
    return (games_dir or config.GAMES_DIR) / game_id / CORNERS_FILENAME


def save_corners(game_id: str, corners: Sequence[Sequence[float]], games_dir: Optional[Path] = None) -> Path:
    path = corners_path(game_id, games_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"corners": [[float(x), float(y)] for x, y in order_corners(corners)]}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def load_corners(game_id: str, games_dir: Optional[Path] = None) -> Optional[np.ndarray]:
    path = corners_path(game_id, games_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return order_corners(data["corners"])
    except (ValueError, KeyError, TypeError):
        return None


def load_calibration(game_id: str, games_dir: Optional[Path] = None, size: int = BOARD_VIEW_SIZE) -> Optional[BoardCalibration]:
    """Rebuild a saved calibration from board_corners.json. Returns None if missing or invalid."""
    corners = load_corners(game_id, games_dir)
    if corners is None:
        return None
    try:
        return compute_calibration(corners, size)
    except ValueError:
        return None
