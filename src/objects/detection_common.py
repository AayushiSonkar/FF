"""
FairStrike - detection_common.py
Shared helpers for striker and coin detection (avoids duplicated logic).

All coordinates are in the "board view": the square top-down image after calibration.
These are prototype parameters, not measurements of a physical board.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

KIND_STRIKER = "striker"
KIND_COIN_BLACK = "coin_black"
KIND_COIN_WHITE = "coin_white"
KIND_QUEEN = "queen"

Point = Tuple[float, float]


@dataclass(frozen=True)
class Detection:
    """A detected object. Confidence is a heuristic score (0..1), not an accuracy."""

    kind: str
    center: Point
    radius: float
    confidence: float

    @property
    def group(self) -> str:
        """For the tracker: 'striker' or 'coin'."""
        return "striker" if self.kind == KIND_STRIKER else "coin"


@dataclass(frozen=True)
class CircleCandidate:
    center: Point
    radius: float
    edge_support: float  # 0..1: fraction of circle perimeter points that lie on an edge


@dataclass(frozen=True)
class ColorStats:
    hue: float
    saturation: float
    value: float
    red_fraction: float


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def edge_support(edges: np.ndarray, center: Point, radius: float, samples: int = 48) -> float:
    """Fraction of the circle perimeter that lies on edge pixels."""
    height, width = edges.shape[:2]
    hits = 0
    for i in range(samples):
        angle = 2.0 * math.pi * i / samples
        x = int(round(center[0] + radius * math.cos(angle)))
        y = int(round(center[1] + radius * math.sin(angle)))
        if 0 <= x < width and 0 <= y < height and edges[y, x] > 0:
            hits += 1
    return hits / samples


def find_circle_candidates(
    board_bgr: np.ndarray,
    min_radius: int,
    max_radius: int,
    param2: int = 16,
    canny_low: int = 50,
    canny_high: int = 130,
) -> List[CircleCandidate]:
    """Candidates from HoughCircles, each with an edge-support score (used for filtering)."""
    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)
    edges = cv2.Canny(blurred, int(canny_low), int(canny_high))
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))

    # minDist: circles whose centres are closer than this are merged to one candidate.
    # Using 1.5 × min_radius avoids the dense cluster of false positives that the board
    # centre rosette produces when minDist equals min_radius.
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(8, int(min_radius * 1.5)),
        param1=100,
        param2=param2,
        minRadius=int(min_radius),
        maxRadius=int(max_radius),
    )
    if circles is None:
        return []

    candidates = []
    for x, y, r in circles[0]:
        center = (float(x), float(y))
        candidates.append(CircleCandidate(center, float(r), edge_support(edges, center, float(r))))
    return candidates


def _roi_slice(
    board_bgr: np.ndarray, center: Point, radius_scale: float, radius: float
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Slice a tight bounding ROI around `(center, radius * radius_scale)` to avoid full-frame cvtColor."""
    h, w = board_bgr.shape[:2]
    pad = int(math.ceil(radius * radius_scale)) + 2
    cx, cy = int(round(center[0])), int(round(center[1]))
    x0 = max(0, cx - pad)
    y0 = max(0, cy - pad)
    x1 = min(w, cx + pad + 1)
    y1 = min(h, cy + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 0, 3), dtype=board_bgr.dtype), (cx, cy)
    return board_bgr[y0:y1, x0:x1], (cx - x0, cy - y0)


def circle_color_stats(board_bgr: np.ndarray, center: Point, radius: float, shrink: float = 0.6) -> ColorStats:
    """HSV summary inside the circle (slightly shrunk)."""
    roi, local_center = _roi_slice(board_bgr, center, shrink, radius)
    if roi.size == 0:
        return ColorStats(0.0, 0.0, 0.0, 0.0)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    cv2.circle(mask, local_center, max(1, int(radius * shrink)), 255, -1)
    pixels = hsv[mask > 0]
    if pixels.size == 0:
        return ColorStats(0.0, 0.0, 0.0, 0.0)
    h, s, v = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    red = ((h < 10) | (h > 165)) & (s > 90) & (v > 70)
    return ColorStats(float(np.median(h)), float(s.mean()), float(v.mean()), float(red.mean()))


def sample_color_reference(board_bgr: np.ndarray, center: Point, radius: int = 6) -> Tuple[float, float, float]:
    """Read the median HSV colour around a user click on a coin/striker."""
    x, y = int(round(center[0])), int(round(center[1]))
    patch = board_bgr[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
    if patch.size == 0:
        return 0.0, 0.0, 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3)
    return tuple(float(value) for value in np.median(pixels, axis=0))


def matches_color_reference(stats: ColorStats, reference: Tuple[float, float, float]) -> bool:
    """Compare HSV with a user-sampled reference, allowing moderate lighting variation."""
    hue, saturation, value = reference
    hue_gap = abs(stats.hue - hue)
    hue_gap = min(hue_gap, 180.0 - hue_gap)
    hue_matches = max(stats.saturation, saturation) < 30.0 or hue_gap <= 8.0
    return hue_matches and abs(stats.saturation - saturation) <= 50.0 and abs(stats.value - value) <= 85.0


def ring_color_stats(board_bgr: np.ndarray, center: Point, radius: float,
                     inner: float = 1.4, outer: float = 1.9) -> ColorStats:
    """HSV median of the ring AROUND a circle (the local background, e.g. the wooden board)."""
    roi, local_center = _roi_slice(board_bgr, center, outer, radius)
    if roi.size == 0:
        return ColorStats(0.0, 0.0, 0.0, 0.0)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    cv2.circle(mask, local_center, int(round(radius * outer)), 255, -1)
    cv2.circle(mask, local_center, int(round(radius * inner)), 0, -1)
    pixels = hsv[mask > 0]
    if pixels.size == 0:
        return ColorStats(0.0, 0.0, 0.0, 0.0)
    return ColorStats(float(np.median(pixels[:, 0])), float(np.median(pixels[:, 1])),
                      float(np.median(pixels[:, 2])), 0.0)


def circle_contrast(board_bgr: np.ndarray, center: Point, radius: float) -> float:
    """Colour difference (Lab, roughly delta-E) between the inside of a circle and the ring around it."""
    roi, local_center = _roi_slice(board_bgr, center, 1.9, radius)
    if roi.size == 0:
        return 0.0
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    inside = np.zeros(lab.shape[:2], np.uint8)
    ring = np.zeros_like(inside)
    cv2.circle(inside, local_center, max(1, int(radius * 0.6)), 255, -1)
    cv2.circle(ring, local_center, int(round(radius * 1.9)), 255, -1)
    cv2.circle(ring, local_center, int(round(radius * 1.4)), 0, -1)
    if not inside.any() or not ring.any():
        return 0.0
    inner_mean = lab[inside > 0].mean(axis=0)
    ring_median = np.median(lab[ring > 0], axis=0)
    scale = np.array([100.0 / 255.0, 1.0, 1.0], np.float32)  # OpenCV L is 0..255; a and b are offset by 128
    return float(np.linalg.norm((inner_mean - ring_median) * scale))


def is_inside_board(center: Point, radius: float, board_size: int, margin: float = 0.0) -> bool:
    return (
        center[0] - radius >= margin
        and center[1] - radius >= margin
        and center[0] + radius <= board_size - margin
        and center[1] + radius <= board_size - margin
    )


def is_near_any(center: Point, points: Sequence[Point], limit: float) -> bool:
    return any(distance(center, p) <= limit for p in points)


def is_wooden_board_surface(board_bgr: np.ndarray) -> bool:
    """Return True when the central playing area has warm wood hue (not a green-felt board)."""
    if board_bgr is None or board_bgr.size == 0:
        return True
    h, w = board_bgr.shape[:2]
    patch = board_bgr[int(h * 0.3): int(h * 0.7), int(w * 0.3): int(w * 0.7)]
    if patch.size == 0:
        return True
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return float(np.median(hsv[:, :, 0])) < 32.0


def is_green_surround_artifact(
    center: Point,
    size: int,
    pockets: Sequence[Point],
    pocket_rad: float,
    stats: ColorStats,
    ring: ColorStats,
    is_wood_board: bool,
) -> bool:
    """Reject corner pocket holes / green table surround circles on wooden boards."""
    if not is_wood_board:
        return False
    near_corner = is_near_any(center, pockets, pocket_rad * 3.8)
    green_ring = 35.0 <= ring.hue <= 90.0 and ring.saturation >= 75.0
    if near_corner and (
        green_ring
        or (35.0 <= stats.hue <= 90.0 and stats.saturation >= 70.0 and stats.value < 105.0)
    ):
        return True
    cx, cy = center
    edge_dist = min(cx, cy, size - cx, size - cy)
    if edge_dist < size * 0.16 and 35.0 <= ring.hue <= 90.0 and ring.saturation >= 95.0:
        return True
    return False


def radius_score(radius: float, expected: float) -> float:
    return max(0.0, 1.0 - abs(radius - expected) / expected)


def suppress_duplicates(detections: Sequence[Detection], min_gap: float) -> List[Detection]:
    """Keep only the highest-confidence circle among nearby duplicates."""
    kept: List[Detection] = []
    for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if all(distance(det.center, k.center) >= min_gap for k in kept):
            kept.append(det)
    return kept
