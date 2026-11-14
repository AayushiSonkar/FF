"""
FairStrike - click_calibration.py
Logic for the 4-corner calibration by CLICKING on the board image inside the Streamlit page (no OpenCV popup window).

This module has NO Streamlit code. It only does:
- convert a click on the displayed (possibly resized) image to ORIGINAL frame coordinates
- remember clicks (ignore repeats of the same click and clicks after the 4th point)
- check the 4 points (enough points, not crossing each other, not too close) and then reuse the EXISTING
  validate_corners() of board_selection.py. The perspective maths stays in board_calibration.py.
- draw numbered points and connecting lines
- find calibrations saved by earlier games, so calibration can be a one-time setup
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src import config
from src.board.board_selection import load_corners, validate_corners

CORNER_NAMES = ["TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT"]
CORNER_SHORT = ["TL", "TR", "BR", "BL"]
MAX_POINTS = 4
MIN_POINT_DISTANCE = 10.0  # pixels in the original frame

Point = Tuple[float, float]


def click_to_frame_point(click: Optional[Dict], frame_shape: Sequence[int]) -> Optional[Point]:
    """
    Convert a click on the DISPLAYED image to a point in the ORIGINAL frame.
    `click` is what the click component returns: x, y and the displayed width and height.
    """
    if not click:
        return None
    try:
        x, y = float(click["x"]), float(click["y"])
    except (KeyError, TypeError, ValueError):
        return None
    frame_height, frame_width = frame_shape[:2]
    shown_width = float(click.get("width") or frame_width)
    shown_height = float(click.get("height") or frame_height)
    if shown_width <= 0 or shown_height <= 0:
        return None
    frame_x = min(max(x * frame_width / shown_width, 0.0), frame_width - 1.0)
    frame_y = min(max(y * frame_height / shown_height, 0.0), frame_height - 1.0)
    return round(frame_x, 1), round(frame_y, 1)


def click_signature(click: Optional[Dict]) -> Optional[tuple]:
    """Identity of a click, so the same click is not counted again when Streamlit reruns."""
    if not click:
        return None
    return tuple(click.get(key) for key in ("x", "y", "width", "height", "unix_time"))


@dataclass
class ClickResult:
    points: List[Point]
    signature: Optional[tuple]
    message: str = ""
    level: str = "info"  # "info" or "warning"
    added: bool = False


def register_click(points: Sequence[Point], last_signature: Optional[tuple], click: Optional[Dict],
                   frame_shape: Sequence[int]) -> ClickResult:
    """Add a click as the next corner. Repeated clicks and clicks after the 4th point are ignored."""
    current = list(points)
    signature = click_signature(click)
    if signature is None or signature == last_signature:
        return ClickResult(current, last_signature)
    if len(current) >= MAX_POINTS:
        return ClickResult(current, signature, "4 points are already selected. Press 'Reset Points' to choose again.",
                           "warning")
    point = click_to_frame_point(click, frame_shape)
    if point is None:
        return ClickResult(current, signature)
    current.append(point)
    number = len(current)
    message = f"Point {number} saved ({CORNER_NAMES[number - 1]}) at x={point[0]:.0f}, y={point[1]:.0f}."
    return ClickResult(current, signature, message, "info", True)


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    """True if the segments a-b and c-d cross each other."""
    return (_orientation(a, b, c) * _orientation(a, b, d) < 0) and (_orientation(c, d, a) * _orientation(c, d, b) < 0)


def polygon_self_intersects(points: Sequence[Point]) -> bool:
    """For 4 points in click order: do the opposite sides cross (a 'bow-tie')? That means a wrong click order."""
    p = list(points)
    return segments_cross(p[0], p[1], p[2], p[3]) or segments_cross(p[1], p[2], p[3], p[0])


def validate_click_corners(points: Sequence[Point], frame_shape: Sequence[int]) -> np.ndarray:
    """
    Check the clicked points and return the 4 corners ordered TL, TR, BR, BL (original frame coordinates).
    Raises ValueError with a clear message. Bounds and area are checked by the existing validate_corners().
    """
    count = len(points)
    if count < MAX_POINTS:
        raise ValueError(f"Please select 4 corners ({count} of 4 selected).")
    if count > MAX_POINTS:
        raise ValueError("More than 4 points are selected. Press 'Reset Points' and select the 4 corners again.")
    for i in range(MAX_POINTS):
        for j in range(i + 1, MAX_POINTS):
            if math.dist(points[i], points[j]) < MIN_POINT_DISTANCE:
                raise ValueError(f"Points {i + 1} and {j + 1} are almost at the same place. Press 'Reset Points'.")
    if polygon_self_intersects(points):
        raise ValueError("The lines between the points cross each other. Click the corners in order around the board: "
                         "TOP-LEFT, TOP-RIGHT, BOTTOM-RIGHT, BOTTOM-LEFT.")
    return validate_corners(points, frame_shape)


def draw_click_points(frame: np.ndarray, points: Sequence[Point]) -> np.ndarray:
    """Copy of the frame with numbered points and the connecting lines (the 4th point closes the shape)."""
    image = frame.copy()
    pixels = [(int(round(x)), int(round(y))) for x, y in points]
    for start, end in zip(pixels, pixels[1:]):
        cv2.line(image, start, end, (0, 255, 0), 2)
    if len(pixels) == MAX_POINTS:
        cv2.line(image, pixels[-1], pixels[0], (0, 255, 0), 2)
    for number, (x, y) in enumerate(pixels, start=1):
        cv2.circle(image, (x, y), 8, (255, 255, 255), -1)
        cv2.circle(image, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(image, f"{number} {CORNER_SHORT[number - 1]}", (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return image


@dataclass
class SavedCalibration:
    game_id: str
    corners: np.ndarray = field(repr=False)


def find_saved_calibrations(games_dir: Optional[Path] = None) -> List[SavedCalibration]:
    """Calibrations saved by earlier games (board_corners.json), newest game first."""
    base = Path(games_dir) if games_dir else config.GAMES_DIR
    if not base.is_dir():
        return []
    found = []
    for folder in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True):
        corners = load_corners(folder.name, base)
        if corners is not None:
            found.append(SavedCalibration(folder.name, corners))
    return found


# ----------------------------------------------------------------------------------------------------------------
# Calibration diagnostics: is the calibrated image really "only the board"? (heuristics, warnings only)
# ----------------------------------------------------------------------------------------------------------------
GREEN_WARNING_FRACTION = 0.12   # more green than this in the calibrated board: the selection probably includes the surround
MIN_BOARD_SIDE_PX = 300         # a board narrower than this in the camera frame is enlarged a lot (blurry) in the 600 px view


def green_fraction(board_bgr: np.ndarray) -> float:
    """Fraction of strongly green pixels. The digital board used for the prototype sits on a green background."""
    hsv = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2HSV)
    green = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 60)
    return float(green.mean())


@dataclass
class CalibrationReport:
    valid: bool
    frame_size: Tuple[int, int]
    board_size: Tuple[int, int]
    corners: Dict[str, Point]
    coverage: float        # fraction of the camera frame covered by the selected quadrilateral
    side_px: float         # approximate board side in the camera frame (pixels)
    upscale: float         # how much the board is enlarged to reach the calibrated size
    green_fraction: float
    black_row_fraction: float
    warnings: List[str] = field(default_factory=list)


def calibration_report(corners: Sequence[Sequence[float]], frame: np.ndarray, board: np.ndarray) -> CalibrationReport:
    """Facts and warnings about a calibration: frame, selected corners and the calibrated board image."""
    frame_h, frame_w = frame.shape[:2]
    board_h, board_w = board.shape[:2]
    points = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    area = float(cv2.contourArea(cv2.convexHull(points)))
    side = math.sqrt(area) if area > 0 else 0.0
    greenish = green_fraction(board)
    black_rows = float((frame.reshape(frame_h, -1).mean(axis=1) < 6).mean())
    not_blank = bool(board.size) and float(board.std()) > 1.0
    warnings: List[str] = []
    if not not_blank:
        warnings.append("The calibrated image is empty or one flat colour. Reset the points and click the corners again.")
    if greenish > GREEN_WARNING_FRACTION:
        warnings.append(f"The calibrated image contains {greenish * 100:.0f}% green background. The selected corners are "
                        "probably outside the wooden board. Reset and click the OUTER corners of the wooden board.")
    if 0 < side < MIN_BOARD_SIDE_PX:
        warnings.append(f"The board is only about {side:.0f} px wide in the camera frame, so the calibrated image is a "
                        f"{board_w / side:.1f}x enlargement (blurry). For reliable detection move the phone closer or zoom "
                        f"in so that the board is at least {MIN_BOARD_SIDE_PX} px wide.")
    if black_rows >= 0.10:
        warnings.append(f"{black_rows * 100:.0f}% of the camera frame rows are completely black (letterbox bars), so the "
                        "real picture is smaller than the frame size.")
    names = dict(zip(CORNER_SHORT, [(float(x), float(y)) for x, y in points]))
    return CalibrationReport(not_blank, (frame_w, frame_h), (board_w, board_h), names,
                             area / float(frame_w * frame_h), side, (board_w / side) if side else 0.0,
                             greenish, black_rows, warnings)


@dataclass
class DetectionCheck:
    striker: Optional[object]
    coins: list
    counts: Dict[str, int]
    annotated: np.ndarray
    warnings: List[str] = field(default_factory=list)


def detect_on_calibrated_board(board: np.ndarray, queen_color_reference=None, striker_color_reference=None,
                               black_color_reference=None, white_color_reference=None) -> DetectionCheck:
    """
    Read-only check: run the striker and coin detectors on the CALIBRATED BOARD IMAGE ONLY.
    No thresholds are changed and nothing is saved.
    """
    from src.evidence.evidence_manager import draw_detections
    from src.objects import coin_detection, striker_detection

    striker = striker_detection.detect_striker(board, color_reference=striker_color_reference).best
    coins = coin_detection.detect_coins(
        board, exclude=[striker] if striker else [], queen_color_reference=queen_color_reference,
        black_color_reference=black_color_reference, white_color_reference=white_color_reference,
    ).coins
    counts: Dict[str, int] = {}
    for coin in coins:
        counts[coin.kind] = counts.get(coin.kind, 0) + 1
    warnings: List[str] = []
    if striker is None:
        warnings.append("No striker was found.")
    if counts.get("queen", 0) > 1:
        warnings.append(f"{counts['queen']} queens were found, but a game has only one: probably false detections.")
    if len(coins) > 19:
        warnings.append(f"{len(coins)} coins were found, but a game has at most 19: probably false detections "
                        "(check the calibrated board for background or UI parts).")
    annotated = draw_detections(board, ([striker] if striker else []) + coins)
    return DetectionCheck(striker, coins, counts, annotated, warnings)
