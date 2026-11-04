"""
FairStrike - striker_detection.py
Striker detection = candidate generation (HoughCircles) + filtering.

Filters: radius range, board ROI, distance from pocket zones, edge support (circle-like outline),
radius closeness, optional temporal consistency (pichhla striker position).

LIMITATIONS (honest):
- Striker and coins are separated mainly by SIZE. If the digital board has different proportions,
  the StrikerParams radius values must be changed.
- Hands, shadows or glare can cause wrong detections or misses. Confidence is a heuristic score.
- Manual fallback: striker_from_manual().
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from src.board.board_calibration import pocket_centers, pocket_radius
from src.objects.detection_common import (
    KIND_STRIKER,
    Detection,
    Point,
    distance,
    find_circle_candidates,
    is_inside_board,
    is_near_any,
    radius_score,
)


@dataclass(frozen=True)
class StrikerParams:
    """Values in board-view pixels (600x600). Prototype values."""

    min_radius: int = 17
    max_radius: int = 26
    expected_radius: float = 20.0
    min_edge_support: float = 0.55
    min_confidence: float = 0.45
    temporal_bonus: float = 0.10
    temporal_distance: float = 60.0


@dataclass
class StrikerResult:
    """Structured striker detection result."""

    best: Optional[Detection]
    candidates: List[Detection] = field(default_factory=list)
    source: str = "none"  # "auto", "manual", "none"
    message: str = ""


def striker_from_manual(center: Point, radius: float = 20.0) -> Detection:
    """Manual fallback: the user supplied the striker position."""
    return Detection(KIND_STRIKER, (float(center[0]), float(center[1])), float(radius), 1.0)


def detect_striker(
    board_bgr: np.ndarray,
    params: StrikerParams = StrikerParams(),
    previous_center: Optional[Point] = None,
) -> StrikerResult:
    """Find the striker in the board view."""
    size = board_bgr.shape[1]
    pockets = pocket_centers(size)
    pocket_limit = pocket_radius(size) * 1.5

    detections: List[Detection] = []
    for cand in find_circle_candidates(board_bgr, params.min_radius, params.max_radius):
        if cand.edge_support < params.min_edge_support:
            continue
        if not is_inside_board(cand.center, cand.radius, size):
            continue
        if is_near_any(cand.center, pockets, pocket_limit):
            continue
        confidence = 0.6 * cand.edge_support + 0.4 * radius_score(cand.radius, params.expected_radius)
        if previous_center is not None and distance(cand.center, previous_center) <= params.temporal_distance:
            confidence += params.temporal_bonus
        confidence = min(1.0, confidence)
        if confidence >= params.min_confidence:
            detections.append(Detection(KIND_STRIKER, cand.center, cand.radius, round(confidence, 3)))

    detections.sort(key=lambda d: d.confidence, reverse=True)
    if not detections:
        return StrikerResult(None, [], "none", "Striker not found (detection is not perfect and may miss it).")
    return StrikerResult(detections[0], detections, "auto", "Striker found (heuristic confidence).")
