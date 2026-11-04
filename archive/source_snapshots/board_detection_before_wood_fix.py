"""
FairStrike - board_detection.py
Automatic board detection (classical OpenCV): grayscale -> blur -> Canny -> morphology ->
contours -> polygon approximation -> rectangularity/aspect ratio, plus wood-colour mask.

LIMITATIONS (honest):
- The outer panel, table, or rectangles inside the board can cause confusion.
- Confidence is a heuristic score, not an accuracy percentage.
- When detection is unreliable, use manual corner selection (board_selection.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.board.board_calibration import order_corners

MAX_WORKING_SIDE = 640
MIN_ACCEPT_SCORE = 0.65


@dataclass
class BoardDetection:
    """Result of board detection."""

    found: bool
    corners: Optional[np.ndarray]  # (4,2) ordered, original frame coordinates
    confidence: float
    method: str
    message: str


def _wood_mask(bgr: np.ndarray) -> np.ndarray:
    """Mask of wooden/beige board-like colour (HSV)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (5, 40, 90), (35, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)


def _edge_mask(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)


def _side_lengths(quad: np.ndarray) -> List[float]:
    return [float(np.linalg.norm(quad[i] - quad[(i + 1) % 4])) for i in range(4)]


def _squareness(quad: np.ndarray) -> float:
    s = _side_lengths(quad)
    width, height = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
    return min(width, height) / max(width, height) if max(width, height) > 0 else 0.0


def _quad_from_contour(contour: np.ndarray) -> Optional[np.ndarray]:
    """Convert a contour to a 4-corner shape (approxPolyDP, otherwise minAreaRect)."""
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        return approx.reshape(4, 2).astype(np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    rect_area = cv2.contourArea(box)
    if rect_area > 0 and cv2.contourArea(contour) / rect_area > 0.85:
        return box.astype(np.float32)
    return None


def _score_quad(quad: np.ndarray, contour: np.ndarray, wood: np.ndarray, image_area: float) -> float:
    area = cv2.contourArea(quad)
    ratio = area / image_area
    if ratio < 0.12 or ratio > 0.95:
        return 0.0
    squareness = _squareness(quad)
    if squareness < 0.6:
        return 0.0
    rectangularity = min(1.0, cv2.contourArea(contour) / area) if area > 0 else 0.0
    mask = np.zeros(wood.shape, np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    wood_fraction = float((wood[mask > 0] > 0).mean()) if mask.any() else 0.0
    return 0.45 * rectangularity + 0.30 * squareness + 0.25 * wood_fraction


def _best_quad(mask: np.ndarray, wood: np.ndarray, mode: int) -> Tuple[float, Optional[np.ndarray]]:
    contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)
    image_area = float(mask.shape[0] * mask.shape[1])
    best_score, best_quad = 0.0, None
    for contour in contours:
        if cv2.contourArea(contour) < 0.1 * image_area:
            continue
        quad = _quad_from_contour(contour)
        if quad is None:
            continue
        score = _score_quad(quad, contour, wood, image_area)
        if score > best_score:
            best_score, best_quad = score, quad
    return best_score, best_quad


def detect_board(frame: np.ndarray) -> BoardDetection:
    """Find the board in a frame. Result has found/corners/confidence/method/message."""
    if frame is None or frame.size == 0:
        return BoardDetection(False, None, 0.0, "none", "The frame is empty.")

    height, width = frame.shape[:2]
    scale = min(1.0, MAX_WORKING_SIDE / max(height, width))
    small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame

    wood = _wood_mask(small)
    options = [
        ("wood_color", wood, cv2.RETR_EXTERNAL),
        ("edges", _edge_mask(small), cv2.RETR_LIST),
    ]
    best_score, best_quad, best_method = 0.0, None, "none"
    for method, mask, mode in options:
        score, quad = _best_quad(mask, wood, mode)
        if quad is not None and score > best_score:
            best_score, best_quad, best_method = score, quad, method

    if best_quad is None or best_score < MIN_ACCEPT_SCORE:
        return BoardDetection(
            False, None, best_score, best_method,
            "The board could not be detected reliably. Please enter the corners manually.",
        )

    corners = order_corners(best_quad / scale)
    return BoardDetection(
        True, corners, round(best_score, 3), best_method,
        "Board candidate found (heuristic score, not accuracy). Please verify it in the preview.",
    )
