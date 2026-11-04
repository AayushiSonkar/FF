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


@dataclass
class CoinResult:
    """Structured coin detection result."""

    coins: List[Detection] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    message: str = ""


def classify_coin(stats: ColorStats, params: CoinParams = CoinParams(),
                  ring: Optional[ColorStats] = None) -> Optional[tuple]:
    """
    Return (kind, color_score), or None if the colour matches no coin type.
    With `ring` (the board colour around the coin) the decision is RELATIVE to the board, which is needed for
    real digital boards (their "black" coins are dark blue-grey, not black). Without it, absolute limits are used.
    """
    if stats.red_fraction >= params.queen_min_red_fraction:
        return KIND_QUEEN, min(1.0, stats.red_fraction)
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
) -> CoinResult:
    """Find coins in the board view. Detections passed in `exclude` (e.g. the striker) are skipped."""
    size = board_bgr.shape[1]
    pockets = pocket_centers(size)
    pocket_limit = pocket_radius(size) * 1.2

    found: List[Detection] = []
    for cand in find_circle_candidates(board_bgr, params.min_radius, params.max_radius):
        if not is_inside_board(cand.center, cand.radius, size):
            continue
        if is_near_any(cand.center, pockets, pocket_limit):
            continue
        if any(distance(cand.center, e.center) < e.radius for e in exclude):
            continue
        contrast = circle_contrast(board_bgr, cand.center, cand.radius)
        if cand.edge_support < params.min_edge_support and contrast < params.min_contrast:
            continue  # neither a clear outline nor a clear colour difference: probably a board marking
        classified = classify_coin(circle_color_stats(board_bgr, cand.center, cand.radius), params,
                                   ring_color_stats(board_bgr, cand.center, cand.radius))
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
