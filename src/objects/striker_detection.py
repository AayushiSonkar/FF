from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from src.board.board_calibration import (
    pocket_centers,
    pocket_radius,
    evaluate_striker_baseline,
)
from src.objects.detection_common import (
    KIND_STRIKER,
    Detection,
    Point,
    distance,
    find_circle_candidates,
    is_inside_board,
    is_near_any,
    circle_color_stats,
    circle_contrast,
    is_green_surround_artifact,
    is_wooden_board_surface,
    matches_color_reference,
    radius_score,
    ring_color_stats,
)


@dataclass(frozen=True)
class StrikerParams:
    """Values in board-view pixels (600x600). Prototype values."""

    min_radius: int = 19            # coins on the real board measure up to r = 18, the striker r = 21
    max_radius: int = 28
    expected_radius: float = 21.5   # measured on a real digital-board frame (600 x 600 board view)
    min_edge_support: float = 0.55
    min_contrast: float = 16.0      # contrast against board surface (filters printed artwork)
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
    color_reference: Optional[tuple] = None,
) -> StrikerResult:
    """Find the striker in the board view."""
    size = board_bgr.shape[1]
    pockets = pocket_centers(size)
    pocket_limit = pocket_radius(size) * 1.5
    is_wood_board = is_wooden_board_surface(board_bgr)

    # Printed circular turn arrows on the 4 diagonal axes of the board.
    # Exclude them so their circular black outlines are not mistaken for the striker.
    arrow_markings = [
        (size * 0.315, size * 0.348),
        (size * 0.615, size * 0.347),
        (size * 0.318, size * 0.648),
        (size * 0.617, size * 0.647),
    ]
    arrow_limit = size * 0.055
    board_center = (size * 0.5, size * 0.5)

    detections: List[Detection] = []

    def _eval_candidates(candidates, allow_small_baseline: bool = False) -> None:
        for cand in candidates:
            if cand.edge_support < params.min_edge_support:
                continue
            if not is_inside_board(cand.center, cand.radius, size, margin=20.0):
                continue
            if is_near_any(cand.center, pockets, pocket_limit):
                continue
            if is_near_any(cand.center, arrow_markings, arrow_limit):
                continue
            contrast = circle_contrast(board_bgr, cand.center, cand.radius)
            if contrast < params.min_contrast:
                continue
            if distance(cand.center, board_center) <= size * 0.11 and contrast < 22.0:
                continue
            color_stats = circle_color_stats(board_bgr, cand.center, cand.radius)
            ring_stats = ring_color_stats(board_bgr, cand.center, cand.radius)
            if is_green_surround_artifact(
                cand.center, size, pockets, pocket_radius(size), color_stats, ring_stats, is_wood_board
            ):
                continue
            if color_reference is not None:
                if not matches_color_reference(color_stats, color_reference):
                    continue
            elif color_stats.red_fraction >= 0.5:
                continue
            diag = evaluate_striker_baseline(cand.center, size)
            if cand.radius < params.min_radius:
                if not allow_small_baseline:
                    continue
                is_coin_achromatic = color_stats.saturation <= 48.0
                if not (
                    diag.confidence >= 0.70
                    and cand.edge_support >= 0.75
                    and contrast >= 20.0
                    and not is_coin_achromatic
                ):
                    continue
            corner_circles = [
                (0.175 * size, 0.165 * size),
                (0.825 * size, 0.165 * size),
                (0.175 * size, 0.835 * size),
                (0.825 * size, 0.835 * size),
            ]
            is_printed_corner_circle = any(distance(cand.center, pt) < 22.0 for pt in corner_circles)
            if is_printed_corner_circle and color_reference is None:
                baseline_bonus = 0.05 * diag.confidence
            else:
                baseline_bonus = 0.30 * diag.confidence
            confidence = (
                0.45 * cand.edge_support
                + 0.25 * radius_score(cand.radius, params.expected_radius)
                + baseline_bonus
            )
            if previous_center is not None and distance(cand.center, previous_center) <= params.temporal_distance:
                confidence += params.temporal_bonus
            confidence = min(1.0, confidence)
            if confidence >= params.min_confidence:
                detections.append(Detection(KIND_STRIKER, cand.center, cand.radius, round(confidence, 3)))

    _eval_candidates(find_circle_candidates(board_bgr, params.min_radius, params.max_radius), allow_small_baseline=False)
    has_baseline_hit = any(evaluate_striker_baseline(d.center, size).confidence >= 0.70 for d in detections)
    if not has_baseline_hit and params.min_radius > 17:
        _eval_candidates(
            find_circle_candidates(board_bgr, 17, params.min_radius),
            allow_small_baseline=True,
        )

    detections.sort(key=lambda d: d.confidence, reverse=True)
    if not detections:
        return StrikerResult(None, [], "none", "Striker not found (detection is not perfect and may miss it).")
    return StrikerResult(detections[0], detections, "auto", "Striker found (heuristic confidence).")
