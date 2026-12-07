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
    is_green_surround_artifact,
    is_inside_board,
    is_near_any,
    is_wooden_board_surface,
    radius_score,
    ring_color_stats,
    suppress_duplicates,
)


@dataclass(frozen=True)
class CoinParams:
    """Values in board-view pixels (600x600). Prototype values."""

    min_radius: int = 12
    max_radius: int = 20
    expected_radius: float = 16.0    # measured on a real digital-board frame (600 x 600 board view)
    min_edge_support: float = 0.45
    min_contrast: float = 9.0        # a coin without a clear outline is accepted if its colour differs from the board
    min_confidence: float = 0.40
    dark_drop: float = 25.0          # a dark coin is at least this much darker (V) than the board around it
    white_saturation_drop: float = 6.0
    black_max_value: float = 80.0
    white_min_value: float = 160.0
    white_max_saturation: float = 45.0
    queen_min_red_fraction: float = 0.5
    queen_hue_low_max: float = 5.0        # pure red on the 0..179 OpenCV hue scale
    queen_hue_high_min: float = 155.0     # pink/magenta queen shades
    queen_min_confidence: float = 0.52    # queen needs stronger evidence than a plain coin
    # Board geometry exclusion zones (as fractions of board_size)
    center_exclusion_radius: float = 0.08  # ignore the printed centre rosette (radius < 8% → 48px on 600px board)
    edge_exclusion_margin: float = 0.04    # ignore the outer decorative frame strip (4% = 24px each side)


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
    if (
        stats.red_fraction >= params.queen_min_red_fraction
        or (
            stats.red_fraction >= 0.35
            and stats.saturation >= 145.0
            and (stats.hue <= 14.0 or stats.hue >= params.queen_hue_high_min)
        )
    ):
        # Red board markings can be circular too. Accept the queen's red/pink/crimson hue shades,
        # and reject other strong-red circles instead of misclassifying them as black coins.
        is_queen_hue = (
            stats.hue <= params.queen_hue_low_max
            or (stats.hue <= 14.0 and stats.saturation >= 145.0)
            or stats.hue >= params.queen_hue_high_min
        )
        if is_queen_hue:
            return KIND_QUEEN, min(1.0, max(stats.red_fraction, 0.72))
        return None
    if ring is not None:
        if stats.value <= ring.value - params.dark_drop:
            # Wood board surface check: warm hue, high saturation, and light wood value is the board surface, not a black coin
            if stats.value > 140.0 and stats.hue < 30.0 and stats.saturation >= 30.0:
                pass
            else:
                return KIND_COIN_BLACK, max(0.0, min(1.0, (ring.value - stats.value) / 80.0))
        if (
            stats.saturation <= ring.saturation - params.white_saturation_drop
            and stats.value >= ring.value - 5
            and stats.saturation <= params.white_max_saturation
        ):
            return KIND_COIN_WHITE, max(0.0, min(1.0, (ring.saturation - stats.saturation) / 40.0 + 0.4))
        # Glare-washed white coin on bright wood: wood saturation is washed out by screen
        # reflection, so brightness separation + low interior saturation carry the signal.
        if (
            stats.value >= 235.0
            and stats.saturation <= 24.0
            and ring.saturation <= 35.0
            and stats.value >= ring.value + 10.0
            and stats.saturation <= ring.saturation - 2.0
        ):
            val_boost = (stats.value - ring.value) / 30.0
            return KIND_COIN_WHITE, max(0.0, min(1.0, 0.45 + 0.4 * val_boost))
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
    **kwargs,
) -> CoinResult:
    """Find coins in the board view. Detections passed in `exclude` (e.g. the striker) are skipped."""
    size = board_bgr.shape[1]
    pockets = pocket_centers(size)
    pocket_limit = pocket_radius(size) * 1.05
    is_wood_board = is_wooden_board_surface(board_bgr)

    # Pre-compute exclusion thresholds.
    # 1. Centre rosette: circular printed artwork that generates many false white detections.
    board_centre = (size * 0.5, size * 0.5)
    centre_limit = size * params.center_exclusion_radius   # default 48px on 600px board

    # 2. Outer decorative strip: red/coloured circles printed near the board border that are
    #    mis-classified as queens. Coins must be strictly inside this inner rectangle.
    edge_margin = size * params.edge_exclusion_margin       # default 42px each side

    found: List[Detection] = []
    for cand in find_circle_candidates(
        board_bgr,
        params.min_radius,
        params.max_radius,
        canny_low=25,
        canny_high=70,
    ):
        if not is_inside_board(cand.center, cand.radius, size):
            continue
        if is_near_any(cand.center, pockets, pocket_limit):
            continue
        if any(distance(cand.center, e.center) < e.radius for e in exclude):
            continue

        contrast = circle_contrast(board_bgr, cand.center, cand.radius)
        color_stats = circle_color_stats(board_bgr, cand.center, cand.radius)
        ring_stats = ring_color_stats(board_bgr, cand.center, cand.radius)
        glare_white_cand = (
            color_stats.value >= 235.0
            and color_stats.saturation <= 24.0
            and ring_stats.value <= color_stats.value - 8.0
            and cand.edge_support >= 0.48
        )
        min_req_contrast = 5.2 if glare_white_cand else params.min_contrast
        if contrast < min_req_contrast:
            continue  # neither a clear outline nor a clear colour difference: probably a board marking
        classified = classify_coin(color_stats, params, ring_stats)
        if classified is None:
            continue

        kind, color_score = classified

        if is_green_surround_artifact(
            cand.center, size, pockets, pocket_radius(size), color_stats, ring_stats, is_wood_board
        ):
            continue

        cx, cy = cand.center

        # --- Centre rosette filter ---
        # The printed rosette (flower + outer petal ring at the centre of the board) has
        # circular features out to ~14.5% of board width. Reject low-contrast detections inside
        # the inner core and warm-wood petal look-alikes across the full rosette ring.
        center_dist = distance(cand.center, board_centre)
        if center_dist < centre_limit:
            if cand.edge_support < 0.60 or contrast < 18.0:
                continue
        elif center_dist < size * 0.145:
            if contrast < 15.0 and color_stats.hue < 25.0 and color_stats.saturation > 28.0:
                continue

        # --- Outer decorative strip filter ---
        # Reject anything whose centre falls in the outer margin band.
        # This removes the red/pink printed circles that are mis-detected as the queen.
        inside_x = edge_margin <= cx <= size - edge_margin
        inside_y = edge_margin <= cy <= size - edge_margin
        if not (inside_x and inside_y):
            continue

        # Reject weak low-contrast border ghosts near pockets and rail seams.
        edge_dist = min(cx, cy, size - cx, size - cy)
        if edge_dist < size * 0.09 and contrast < 12.5 and cand.edge_support < 0.60:
            continue

        # --- Queen-specific extra gate ---
        # Queens in the outermost frame border are almost certainly board artwork,
        # while a real Queen banked near the cushion sits around >= 6% inset (36px).
        if kind == KIND_QUEEN:
            queen_margin = size * 0.06
            if not (queen_margin <= cx <= size - queen_margin
                    and queen_margin <= cy <= size - queen_margin):
                continue

        confidence = (
            0.5 * cand.edge_support
            + 0.3 * color_score
            + 0.2 * radius_score(cand.radius, params.expected_radius)
        )

        # Queens need a higher minimum confidence to reduce false positives from board art.
        min_conf = params.queen_min_confidence if kind == KIND_QUEEN else params.min_confidence
        if confidence >= min_conf:
            found.append(Detection(kind, cand.center, cand.radius, round(confidence, 3)))

    # Use expected_radius × 1.6 so that two real coins that physically touch (~32px gap) are
    # never merged, but Hough duplicates within the same actual coin ARE collapsed.
    suppress_gap = params.expected_radius * 1.6
    coins = suppress_duplicates(found, suppress_gap)
    counts = {k: sum(1 for c in coins if c.kind == k) for k in (KIND_COIN_BLACK, KIND_COIN_WHITE, KIND_QUEEN)}
    return CoinResult(coins, counts, f"{len(coins)} coin(s) found (heuristic, not perfect).")
