"""
FairStrike - board_selection.py
Manual board-corner selection (fallback when automatic detection fails).

In Streamlit the corners come from number inputs. This module provides validation, preview drawing and
JSON save/load. Optional: `python -m src.board.board_selection <image>` offers mouse-click
selection (manual use only, not covered by automated tests).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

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


def select_corners_with_mouse(frame: np.ndarray, window_name: str = "Click 4 board corners") -> Optional[List[List[float]]]:
    """
    Click 4 corners in an OpenCV window. ENTER = confirm, ESC = cancel.
    MANUAL USE ONLY (do not run from inside Streamlit).
    """
    clicks: List[List[float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append([float(x), float(y)])

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)
    result: Optional[List[List[float]]] = None
    while True:
        view = frame.copy()
        for x, y in clicks:
            cv2.circle(view, (int(x), int(y)), 6, (0, 0, 255), -1)
        cv2.imshow(window_name, view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            break
        if key == 13 and len(clicks) == 4:
            result = [list(p) for p in clicks]
            break
    cv2.destroyWindow(window_name)
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.board.board_selection <image_path>")
        raise SystemExit(1)
    image = cv2.imread(sys.argv[1])
    if image is None:
        print("Could not read image:", sys.argv[1])
        raise SystemExit(1)
    picked = select_corners_with_mouse(image)
    print("Selected corners:", picked)
