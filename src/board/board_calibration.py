from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

BOARD_VIEW_SIZE = 600  # normalized board view: 600 x 600 pixels

POCKET_RADIUS_RATIO = 0.045  # pocket radius = size * ratio
POCKET_INSET_RATIO = 0.075   # pocket centre inside the corner (measured on a real digital board frame)

# Striker baseline band (calibrated from actual digital and physical board frames):
# Baseline lines run horizontally at distance ~100px from top and bottom edges (600x600 view).
# Band covers 5% to 25% from board edge (30px to 150px), covering outer line, inner line,
# baseline circles, and striker radius (r ≈ 20px).
# Lateral span covers 12% to 88% along the edge (72px to 528px), safely avoiding corner pockets.
BASELINE_MIN_RATIO = 0.05
BASELINE_MAX_RATIO = 0.25
BASELINE_LATERAL_MIN = 0.12
BASELINE_LATERAL_MAX = 0.88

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


@dataclass(frozen=True)
class BaselineDiagnostic:
    """Detailed geometric diagnostics for striker baseline evaluation."""

    board_size: Tuple[int, int]
    striker_center: Optional[Tuple[float, float]]
    top_baseline_roi: Dict[str, Tuple[float, float]]
    bottom_baseline_roi: Dict[str, Tuple[float, float]]
    dist_to_top_px: float
    dist_to_bottom_px: float
    confidence: float
    classification: str  # 'player1', 'player2', or 'unknown'
    message: str


def evaluate_striker_baseline(
    point: Optional[Point],
    size: int = BOARD_VIEW_SIZE,
    striker_confidence: float = 1.0,
) -> BaselineDiagnostic:
    """
    Evaluate striker baseline location with geometric distance metrics and confidence.

    In calibrated board view (size × size, y=0 top, y=size-1 bottom):
      - Top baseline (Player 2): y in [0.05, 0.25] * size, x in [0.12, 0.88] * size
      - Bottom baseline (Player 1): y in [0.75, 0.95] * size, x in [0.12, 0.88] * size
    """
    lat_min = round(size * BASELINE_LATERAL_MIN, 1)
    lat_max = round(size * BASELINE_LATERAL_MAX, 1)
    top_y_min = round(size * BASELINE_MIN_RATIO, 1)
    top_y_max = round(size * BASELINE_MAX_RATIO, 1)
    bot_y_min = round(size * (1.0 - BASELINE_MAX_RATIO), 1)
    bot_y_max = round(size * (1.0 - BASELINE_MIN_RATIO), 1)

    top_roi = {"x": (lat_min, lat_max), "y": (top_y_min, top_y_max)}
    bot_roi = {"x": (lat_min, lat_max), "y": (bot_y_min, bot_y_max)}

    if point is None:
        return BaselineDiagnostic(
            board_size=(size, size),
            striker_center=None,
            top_baseline_roi=top_roi,
            bottom_baseline_roi=bot_roi,
            dist_to_top_px=float("inf"),
            dist_to_bottom_px=float("inf"),
            confidence=0.0,
            classification="unknown",
            message="Striker not detected on board.",
        )

    x, y = float(point[0]), float(point[1])

    # Clamped distance to Axis-Aligned Bounding Box (AABB)
    def aabb_dist(px: float, py: float, x1: float, x2: float, y1: float, y2: float) -> float:
        dx = max(0.0, x1 - px, px - x2)
        dy = max(0.0, y1 - py, py - y2)
        return float(np.hypot(dx, dy))

    d_top = round(aabb_dist(x, y, lat_min, lat_max, top_y_min, top_y_max), 1)
    d_bot = round(aabb_dist(x, y, lat_min, lat_max, bot_y_min, bot_y_max), 1)

    top_y_center = (top_y_min + top_y_max) / 2.0
    bot_y_center = (bot_y_min + bot_y_max) / 2.0
    half_h = (top_y_max - top_y_min) / 2.0

    # 15px tolerance margin beyond nominal AABB absorbs camera perspective noise,
    # physical board placement tilt, and striker circle centroid detection jitter (~1-3px)
    # without misclassifying centre or boundary-violating striker placements.
    baseline_tol = 15.0

    if d_top <= baseline_tol and (d_top < d_bot or d_bot > baseline_tol):
        # Inside or within tolerance margin of top baseline ROI (Player 2)
        dist_from_line = abs(y - top_y_center)
        raw_conf = max(0.65, 1.0 - 0.35 * (dist_from_line / half_h))
        if d_top > 0.0:
            raw_conf *= (1.0 - 0.3 * (d_top / baseline_tol))
        conf = round(min(1.0, raw_conf * max(0.5, striker_confidence)), 3)
        return BaselineDiagnostic(
            board_size=(size, size),
            striker_center=(round(x, 1), round(y, 1)),
            top_baseline_roi=top_roi,
            bottom_baseline_roi=bot_roi,
            dist_to_top_px=d_top,
            dist_to_bottom_px=d_bot,
            confidence=conf,
            classification="player2",
            message=f"Striker placed on Top Baseline (Player 2) with {int(conf * 100)}% confidence.",
        )
    elif d_bot <= baseline_tol and (d_bot < d_top or d_top > baseline_tol):
        # Inside or within tolerance margin of bottom baseline ROI (Player 1)
        dist_from_line = abs(y - bot_y_center)
        raw_conf = max(0.65, 1.0 - 0.35 * (dist_from_line / half_h))
        if d_bot > 0.0:
            raw_conf *= (1.0 - 0.3 * (d_bot / baseline_tol))
        conf = round(min(1.0, raw_conf * max(0.5, striker_confidence)), 3)
        return BaselineDiagnostic(
            board_size=(size, size),
            striker_center=(round(x, 1), round(y, 1)),
            top_baseline_roi=top_roi,
            bottom_baseline_roi=bot_roi,
            dist_to_top_px=d_top,
            dist_to_bottom_px=d_bot,
            confidence=conf,
            classification="player1",
            message=f"Striker placed on Bottom Baseline (Player 1) with {int(conf * 100)}% confidence.",
        )
    else:
        # Outside both valid baseline ROIs (beyond tolerance) -> strictly UNKNOWN
        min_d = min(d_top, d_bot)
        closer_target = "top" if d_top < d_bot else "bottom"
        return BaselineDiagnostic(
            board_size=(size, size),
            striker_center=(round(x, 1), round(y, 1)),
            top_baseline_roi=top_roi,
            bottom_baseline_roi=bot_roi,
            dist_to_top_px=d_top,
            dist_to_bottom_px=d_bot,
            confidence=0.0,
            classification="unknown",
            message=f"Striker is outside valid baselines ({min_d:.1f}px away from {closer_target} baseline ROI).",
        )


def get_striker_baseline_side(point: Optional[Point], size: int = BOARD_VIEW_SIZE) -> str:
    """
    Return which player's baseline the striker is resting on.

    In the calibrated board view (600×600, y=0 top, y=599 bottom):
      - Player 1 baseline: bottom edge (y near *size*)
      - Player 2 baseline: top edge    (y near 0)
    Both must be within the lateral band [BASELINE_LATERAL_MIN, BASELINE_LATERAL_MAX] × size.

    Returns 'player1', 'player2', or 'unknown'.
    """
    if point is None:
        return "unknown"
    return evaluate_striker_baseline(point, size).classification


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
