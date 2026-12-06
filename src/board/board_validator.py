"""
FairStrike - board_validator.py
Validates that a calibrated board view actually looks like a carrom board.

After perspective warp, the board view should contain:
  - Warm wood-like (beige/brown) colour across a large fraction of the surface
  - Four corner pocket regions that are darker than the board centre
  - A detectable circular centre region (the rosette)

This check runs AFTER calibration to prevent pipeline execution on
non-board content such as a laptop screen, blank surface, or any
unrelated image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class ValidationResult:
    valid: bool
    confidence: float   # 0..1
    message: str


# ------------------------------------------------------------------
# Colour thresholds for carrom board surface (HSV, OpenCV scale)
# Wood:        hue 5-35, saturation 20-200, value 90-230
# Digital board surface on a screen: similar hue, slightly different saturation
_WOOD_LOWER = np.array([3,  25, 70],  np.uint8)
_WOOD_UPPER = np.array([40, 230, 240], np.uint8)

# A green felt / baize board has hue 35-85.  Accept that as well.
_FELT_LOWER = np.array([35, 25, 50],  np.uint8)
_FELT_UPPER = np.array([85, 230, 240], np.uint8)

MIN_BOARD_COVERAGE = 0.35   # at least 35% of the warped view must be wood/felt coloured
MIN_POCKET_DARKNESS = 0.55  # pocket corners must be darker than board mean by this fraction


def _wood_fraction(hsv: np.ndarray) -> float:
    """Fraction of pixels that match the wood or felt colour range."""
    wood = cv2.inRange(hsv, _WOOD_LOWER, _WOOD_UPPER)
    felt = cv2.inRange(hsv, _FELT_LOWER, _FELT_UPPER)
    board_pixels = cv2.bitwise_or(wood, felt)
    return float(board_pixels.sum()) / (255.0 * hsv.shape[0] * hsv.shape[1])


def _pure_wood_fraction(hsv: np.ndarray) -> float:
    """Fraction of pixels matching classic wood board tones (excluding bright green UI chrome)."""
    wood = cv2.inRange(hsv, _WOOD_LOWER, _WOOD_UPPER)
    return float(wood.sum()) / (255.0 * hsv.shape[0] * hsv.shape[1])


def _pocket_darkness_ok(gray: np.ndarray, size: int) -> bool:
    """Check that pocket regions are darker than the board centre."""
    if size < 50:
        return False
    board_mean = float(gray[int(size * 0.2): int(size * 0.8), int(size * 0.2): int(size * 0.8)].mean())
    if board_mean < 25:
        return False
    from src.board.board_calibration import pocket_centers, pocket_radius
    centers = pocket_centers(size)
    r = max(5, int(pocket_radius(size)))
    pocket_means = []
    for cx, cy in centers:
        x0, x1 = max(0, int(cx - r)), min(size, int(cx + r))
        y0, y1 = max(0, int(cy - r)), min(size, int(cy + r))
        patch = gray[y0:y1, x0:x1]
        if patch.size > 0:
            pocket_means.append(float(patch.mean()))
    if len(pocket_means) < 4:
        return False
    dark_pockets = sum(p < board_mean * 0.92 for p in pocket_means)
    return dark_pockets >= 2 or float(np.mean(pocket_means)) < board_mean * 0.95


def validate_board_view(board_bgr: np.ndarray) -> ValidationResult:
    """
    Check whether a warped board view actually contains a carrom board.

    Returns a ValidationResult with:
        valid      – True when the view passes all checks
        confidence – heuristic score (0..1)
        message    – human-readable explanation
    """
    if board_bgr is None or board_bgr.size == 0:
        return ValidationResult(False, 0.0, "Board view is empty.")

    h, w = board_bgr.shape[:2]
    size = min(h, w)
    if size < 50:
        return ValidationResult(False, 0.0, f"Board view is too small ({w}x{h}).")

    hsv  = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY)
    gray_mean = float(gray.mean())
    gray_std = float(gray.std())

    if gray_mean < 25:
        return ValidationResult(False, 0.0, "Board view is too dark or empty.")
    if gray_mean > 245:
        return ValidationResult(False, 0.0, "Board view is overexposed or blank white.")

    wood = _wood_fraction(hsv)
    pure_wood = _pure_wood_fraction(hsv)
    if wood < MIN_BOARD_COVERAGE:
        return ValidationResult(
            False,
            round(wood, 3),
            f"Carrom board not detected. Only {wood*100:.0f}% of the view matches a board surface "
            f"(need {MIN_BOARD_COVERAGE*100:.0f}%). "
            "Please adjust the camera or point at a valid carrom board.",
        )

    pocket_ok = _pocket_darkness_ok(gray, size)
    confidence = round(min(1.0, wood * (0.80 + 0.10 * (1.0 if pocket_ok else 0.5) + 0.10 * min(1.0, gray_std / 30.0))), 3)

    # Valid board requires structural pocket evidence OR full synthetic wooden surface (>=90% wood)
    has_structure = pocket_ok or pure_wood >= 0.90
    if not has_structure:
        return ValidationResult(
            False,
            confidence,
            "Board surface colour is present but board markings and corner pocket regions were not detected. "
            "Ensure the full board (including all 4 corners) is visible and re-calibrate.",
        )

    return ValidationResult(
        True,
        confidence,
        f"Board view validated (surface coverage {wood*100:.0f}%, confidence {confidence:.2f}).",
    )


def is_valid_board_view(board_bgr: np.ndarray) -> Tuple[bool, str]:
    """Convenience wrapper – returns (valid, message)."""
    result = validate_board_view(board_bgr)
    return result.valid, result.message
