from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.board.board_calibration import pocket_centers, pocket_radius
from src.objects.detection_common import (
    KIND_COIN_BLACK,
    KIND_COIN_WHITE,
    KIND_QUEEN,
    ColorStats,
    Detection,
    circle_color_stats,
    circle_contrast,
    distance,
    find_circle_candidates,
    is_inside_board,
    is_near_any,
    matches_color_reference,
    radius_score,
    ring_color_stats,
    suppress_duplicates,
)


@dataclass(frozen=True)
class CoinParams:
    """Values in board-view pixels (600x600). Prototype values."""

    min_radius: int = 12
    max_radius: int = 20
    expected_radius: float = 16.0   # measured on a real digital-board frame (600 x 600 board view)
    min_edge_support: float = 0.45
    min_contrast: float = 9.0       # a coin without a clear outline is accepted if its colour differs from the board
    min_confidence: float = 0.40
    dark_drop: float = 25.0         # a dark coin is at least this much darker (V) than the board around it
    white_saturation_drop: float = 6.0
    black_max_value: float = 80.0
    white_min_value: float = 160.0
    white_max_saturation: float = 60.0
    queen_min_red_fraction: float = 0.5
    queen_hue_low_max: float = 5.0       # pure red on the 0..179 OpenCV hue scale
    queen_hue_high_min: float = 155.0    # pink/magenta queen shades


@dataclass
class CoinResult:
    """Structured coin detection result."""

    coins: List[Detection] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    message: str = ""


def classify_coin(stats: ColorStats, params: CoinParams = CoinParams(),
                  ring: Optional[ColorStats] = None,
                  queen_color_reference: Optional[tuple] = None,
                  black_color_reference: Optional[tuple] = None,
                  white_color_reference: Optional[tuple] = None) -> Optional[tuple]:
    """
    Return (kind, color_score), or None if the colour matches no coin type.
    With `ring` (the board colour around the coin) the decision is RELATIVE to the board, which is needed for
    real digital boards (their "black" coins are dark blue-grey, not black). Without it, absolute limits are used.
    """
    references = (
        (KIND_QUEEN, queen_color_reference),
        (KIND_COIN_BLACK, black_color_reference),
        (KIND_COIN_WHITE, white_color_reference),
    )
    for kind, reference in references:
        if reference is not None and matches_color_reference(stats, reference):
            return kind, 1.0
    if queen_color_reference is None and stats.red_fraction >= params.queen_min_red_fraction:
        # Red board markings can be circular too. Accept the queen's red/pink hue shades,
        # and reject other strong-red circles instead of misclassifying them as black coins.
        is_queen_hue = stats.hue <= params.queen_hue_low_max or stats.hue >= params.queen_hue_high_min
        if is_queen_hue:
            return KIND_QUEEN, min(1.0, stats.red_fraction)
        return None
    if queen_color_reference is not None and stats.red_fraction >= params.queen_min_red_fraction:
        return None
    if ring is not None:
        if stats.value <= ring.value - params.dark_drop:
            return KIND_COIN_BLACK, max(0.0, min(1.0, (ring.value - stats.value) / 80.0))
        if stats.saturation <= ring.saturation - params.white_saturation_drop and stats.value >= ring.value - 5:
            return KIND_COIN_WHITE, max(0.0, min(1.0, (ring.saturation - stats.saturation) / 40.0 + 0.4))
        return None
    if stats.value <= params.black_max_value:
        return KIND_COIN_BLACK, max(0.0, min(1.0, (params.black_max_value - stats.value) / params.black_max_value))
    if stats.value >= params.white_min_value and stats.saturation <= params.white_max_saturation:
        value_part = (stats.value - params.white_min_value) / (255 - params.white_min_value)
        sat_part = (params.white_max_saturation - stats.saturation) / params.white_max_saturation
        return KIND_COIN_WHITE, max(0.0, min(1.0, (value_part + sat_part) / 2))
    return None


def detect_coins(
    board_bgr: np.ndarray,
    exclude: Sequence[Detection] = (),
    params: CoinParams = CoinParams(),
    queen_color_reference: Optional[tuple] = None,
    black_color_reference: Optional[tuple] = None,
    white_color_reference: Optional[tuple] = None,
) -> CoinResult:
    """Find coins in the board view. Detections passed in `exclude` (e.g. the striker) are skipped."""
    size = board_bgr.shape[1]
    pockets = pocket_centers(size)
    pocket_limit = pocket_radius(size) * 1.2
    # Printed red guide circles on the board sit near these eight normalized positions.
    # Ignore them so their circular outlines are not mistaken for the queen.
    guide_markers = [
        (size * 0.24, size * 0.19), (size * 0.78, size * 0.18),
        (size * 0.20, size * 0.23), (size * 0.82, size * 0.22),
        (size * 0.20, size * 0.77), (size * 0.24, size * 0.81),
        (size * 0.82, size * 0.77), (size * 0.78, size * 0.81),
        # Lower guide circles visible in the calibration screenshot.
        (size * 0.23, size * 0.75), (size * 0.80, size * 0.75),
    ]
    guide_marker_limit = size * 0.035

    found: List[Detection] = []
    for cand in find_circle_candidates(board_bgr, params.min_radius, params.max_radius):
        if not is_inside_board(cand.center, cand.radius, size):
            continue
        if is_near_any(cand.center, pockets, pocket_limit):
            continue
        if is_near_any(cand.center, guide_markers, guide_marker_limit):
            continue
        if any(distance(cand.center, e.center) < e.radius for e in exclude):
            continue
        contrast = circle_contrast(board_bgr, cand.center, cand.radius)
        if cand.edge_support < params.min_edge_support and contrast < params.min_contrast:
            continue  # neither a clear outline nor a clear colour difference: probably a board marking
        classified = classify_coin(circle_color_stats(board_bgr, cand.center, cand.radius), params,
                                   ring_color_stats(board_bgr, cand.center, cand.radius), queen_color_reference,
                                   black_color_reference, white_color_reference)
        if classified is None:
            continue
        kind, color_score = classified
        confidence = (
            0.5 * cand.edge_support
            + 0.3 * color_score
            + 0.2 * radius_score(cand.radius, params.expected_radius)
        )
        if confidence >= params.min_confidence:
            found.append(Detection(kind, cand.center, cand.radius, round(confidence, 3)))

    coins = suppress_duplicates(found, params.min_radius * 1.2)
    counts = {k: sum(1 for c in coins if c.kind == k) for k in (KIND_COIN_BLACK, KIND_COIN_WHITE, KIND_QUEEN)}
    return CoinResult(coins, counts, f"{len(coins)} coin(s) found (heuristic, not perfect).")
