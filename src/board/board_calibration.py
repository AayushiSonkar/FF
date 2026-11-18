from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

BOARD_VIEW_SIZE = 600  # normalized board view: 600 x 600 pixels

POCKET_RADIUS_RATIO = 0.045  # pocket radius = size * ratio
POCKET_INSET_RATIO = 0.075   # pocket centre inside the corner (measured on a real digital board frame)

# Striker baseline band (assumption): 4%..16% in from any board edge,
# and 14%..86% along that edge (excluding the pocket corners).
BASELINE_MIN_RATIO = 0.04
BASELINE_MAX_RATIO = 0.16
BASELINE_LATERAL_MIN = 0.14
BASELINE_LATERAL_MAX = 0.86

Point = Tuple[float, float]


def order_corners(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).ravel()  # y - x
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(sums)]   # top-left
    ordered[2] = pts[np.argmax(sums)]   # bottom-right
    ordered[1] = pts[np.argmin(diffs)]  # top-right
    ordered[3] = pts[np.argmax(diffs)]  # bottom-left
    return ordered


@dataclass(frozen=True)
class BoardCalibration:
    """Calibration result: corners + transform matrices + output size."""

    corners: np.ndarray
    matrix: np.ndarray
    inverse_matrix: np.ndarray
    size: int

    def warp(self, frame: np.ndarray) -> np.ndarray:
        """Camera frame -> top-down board view (size x size)."""
        return cv2.warpPerspective(frame, self.matrix, (self.size, self.size))

    def to_board(self, point: Point) -> Point:
        """Map a camera-frame point to a board-view point."""
        src = np.array([[[point[0], point[1]]]], dtype=np.float32)
        out = cv2.perspectiveTransform(src, self.matrix)[0, 0]
        return float(out[0]), float(out[1])

    def to_frame(self, point: Point) -> Point:
        """Map a board-view point to a camera-frame point."""
        src = np.array([[[point[0], point[1]]]], dtype=np.float32)
        out = cv2.perspectiveTransform(src, self.inverse_matrix)[0, 0]
        return float(out[0]), float(out[1])


def compute_calibration(corners: Sequence[Sequence[float]], size: int = BOARD_VIEW_SIZE) -> BoardCalibration:
    """Build a calibration from corners. Raises ValueError for invalid or degenerate corners."""
    ordered = order_corners(corners)
    area = cv2.contourArea(ordered)
    if area < 1000:
        raise ValueError("Board corners are too small or lie on one line (area < 1000 px).")
    if not cv2.isContourConvex(ordered.reshape(-1, 1, 2)):
        raise ValueError("Board corners do not form a convex four-sided shape.")

    destination = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(ordered, destination)
    inverse = cv2.getPerspectiveTransform(destination, ordered)
    return BoardCalibration(ordered, matrix, inverse, size)


def pocket_radius(size: int = BOARD_VIEW_SIZE) -> float:
    return size * POCKET_RADIUS_RATIO


def pocket_centers(size: int = BOARD_VIEW_SIZE) -> List[Point]:
    """Centres of the 4 pockets (in board view)."""
    inset = size * POCKET_INSET_RATIO
    far = size - inset
    return [(inset, inset), (far, inset), (far, far), (inset, far)]


def get_striker_baseline_side(point: Point, size: int = BOARD_VIEW_SIZE) -> str:
    """
    Return which player's baseline the striker is resting on.

    In the calibrated board view (600×600, y=0 top, y=599 bottom):
      - Player 1 baseline: bottom edge (y near *size*)
      - Player 2 baseline: top edge    (y near 0)
    Both must be within the lateral band [BASELINE_LATERAL_MIN, BASELINE_LATERAL_MAX] × size.

    Returns 'player1', 'player2', or 'unknown'.
    """
    x, y = point
    lat_min = size * BASELINE_LATERAL_MIN
    lat_max = size * BASELINE_LATERAL_MAX
    near_min = size * BASELINE_MIN_RATIO    # ~24 px from edge
    near_max = size * BASELINE_MAX_RATIO    # ~96 px from edge

    if lat_min <= x <= lat_max:
        if near_min <= y <= near_max:
            return "player2"                # top baseline
        if (size - near_max) <= y <= (size - near_min):
            return "player1"               # bottom baseline
    return "unknown"


def classify_baseline_side_stable(
    positions: List[Point], size: int = BOARD_VIEW_SIZE, min_agreement: float = 0.6
) -> str:
    """
    Given a list of recent striker positions (while READY), return the most
    consistently detected baseline side.

    Returns 'player1', 'player2', or 'unknown'.
    """
    if not positions:
        return "unknown"
    votes: dict = {"player1": 0, "player2": 0, "unknown": 0}
    for pos in positions:
        votes[get_striker_baseline_side(pos, size)] += 1
    total = len(positions)
    best = max(votes, key=lambda k: votes[k])
    if votes[best] / total >= min_agreement and best != "unknown":
        return best
    return "unknown"


def is_in_baseline_zone(point: Point, size: int = BOARD_VIEW_SIZE) -> bool:
    """Is the striker centre inside a baseline band? (prototype approximation)"""
    x, y = point
    sides = [
        (size - y, x / size),  # bottom edge
        (y, x / size),         # top edge
        (x, y / size),         # left edge
        (size - x, y / size),  # right edge
    ]
    for edge_distance, lateral in sides:
        ratio = edge_distance / size
        if (
            BASELINE_MIN_RATIO <= ratio <= BASELINE_MAX_RATIO
            and BASELINE_LATERAL_MIN <= lateral <= BASELINE_LATERAL_MAX
        ):
            return True
    return False
