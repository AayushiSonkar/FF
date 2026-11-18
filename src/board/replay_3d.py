"""
FairStrike - replay_3d.py
Lightweight 3D Isometric Carrom Board Replay Engine.

Pure OpenCV + NumPy (Zero heavy WebGL/Three.js dependencies).
Applies perspective homography to transform 2D top-down coordinates
into an isometric 3D slanted board representation with:
- 3D extruded wooden board frame with bevel depth
- Realistic 3D cylindrical coins (shadow, rim thickness, colored specular cap)
- 3D motion ribbons for tracked trajectories
- Highlighted foul events with 3D callout banners
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple
import cv2
import numpy as np

from src.board.board_calibration import BOARD_VIEW_SIZE, pocket_centers, pocket_radius
from src.objects.detection_common import (
    KIND_COIN_BLACK,
    KIND_COIN_WHITE,
    KIND_QUEEN,
    KIND_STRIKER,
    Detection,
    Point,
)
from src.rules.rule_engine import Verdict
from src.shot.shot_detector import ShotInfo
from src.tracking.object_tracker import Track

CANVAS_WIDTH = 840
CANVAS_HEIGHT = 620

# 3D Isometric transformation corners for 600x600 board:
ISO_TOP_LEFT = (220.0, 105.0)
ISO_TOP_RIGHT = (620.0, 105.0)
ISO_BOTTOM_RIGHT = (760.0, 505.0)
ISO_BOTTOM_LEFT = (80.0, 505.0)
BOARD_EXTRUSION_PX = 28

# Colors (BGR)
COLOR_BG_DARK = (31, 17, 7)        # Deep navy background
COLOR_WOOD_BASE = (20, 38, 65)      # Dark mahogany wood
COLOR_WOOD_RIM = (45, 80, 135)      # Bevel rim
COLOR_POCKET_DARK = (15, 15, 15)


def get_isometric_homography(board_size: int = BOARD_VIEW_SIZE) -> np.ndarray:
    """Homography matrix mapping 2D top-down (size x size) to 3D slanted isometric plane."""
    src = np.array([
        [0.0, 0.0],
        [float(board_size - 1), 0.0],
        [float(board_size - 1), float(board_size - 1)],
        [0.0, float(board_size - 1)],
    ], dtype=np.float32)

    dst = np.array([
        ISO_TOP_LEFT,
        ISO_TOP_RIGHT,
        ISO_BOTTOM_RIGHT,
        ISO_BOTTOM_LEFT,
    ], dtype=np.float32)

    return cv2.getPerspectiveTransform(src, dst)


def to_iso_point(pt: Point, matrix: np.ndarray) -> Tuple[int, int]:
    """Transform 2D (x, y) into 3D isometric plane coordinates (u, v)."""
    src = np.array([[[pt[0], pt[1]]]], dtype=np.float32)
    dst = cv2.perspectiveTransform(src, matrix)[0, 0]
    return int(round(dst[0])), int(round(dst[1]))


def draw_3d_coin(
    canvas: np.ndarray,
    center_3d: Tuple[int, int],
    radius: float,
    kind: str,
    elevation_y: int = 0,
) -> None:
    """Render a single coin or striker as a 3D cylindrical disc with lighting shading."""
    u, v = center_3d
    rx = max(4, int(radius * 0.92))
    ry = max(2, int(rx * 0.52))  # Isometric perspective foreshortening
    h = 7 if kind != KIND_STRIKER else 10  # Striker is thicker

    top_v = v - h - elevation_y
    base_v = v - elevation_y

    # 1. Base shadow on board felt
    cv2.ellipse(canvas, (u, v + 2), (rx + 2, ry + 1), 0, 0, 360, (15, 15, 15), -1, cv2.LINE_AA)

    # Shading and cap colors (BGR)
    if kind == KIND_COIN_BLACK:
        cap_color = (45, 45, 45)
        rim_color = (25, 25, 25)
        spec_color = (95, 95, 95)
    elif kind == KIND_COIN_WHITE:
        cap_color = (225, 238, 248)
        rim_color = (165, 182, 198)
        spec_color = (255, 255, 255)
    elif kind == KIND_QUEEN:
        cap_color = (65, 45, 225)
        rim_color = (42, 28, 175)
        spec_color = (135, 115, 255)
    else:  # Striker
        cap_color = (175, 215, 65)
        rim_color = (120, 160, 30)
        spec_color = (225, 255, 150)

    # 2. Cylindrical rim (side bevel)
    pts_rim = np.array([
        [u - rx, base_v],
        [u - rx, top_v],
        [u + rx, top_v],
        [u + rx, base_v],
    ])
    cv2.fillPoly(canvas, [pts_rim], rim_color)
    cv2.ellipse(canvas, (u, base_v), (rx, ry), 0, 0, 180, rim_color, -1, cv2.LINE_AA)

    # 3. Top cap
    cv2.ellipse(canvas, (u, top_v), (rx, ry), 0, 0, 360, cap_color, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (u, top_v), (rx, ry), 0, 0, 360, rim_color, 1, cv2.LINE_AA)

    # 4. Specular gloss highlight
    if rx > 5:
        cv2.ellipse(
            canvas,
            (u - int(rx * 0.25), top_v - int(ry * 0.2)),
            (max(1, int(rx * 0.38)), max(1, int(ry * 0.3))),
            -20, 0, 360, spec_color, -1, cv2.LINE_AA,
        )


def render_isometric_board(
    board_bgr: np.ndarray,
    detections: Sequence[Detection] = (),
    tracks: Sequence[Track] = (),
    shot: Optional[ShotInfo] = None,
    verdict: Optional[Verdict] = None,
    show_trajectories: bool = False,
    **kwargs,
) -> np.ndarray:
    """
    Produce a clean 3D isometric rendering of the carrom board,
    coin discs, striker, motion trajectory, and foul status overlay.
    """
    canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), COLOR_BG_DARK, dtype=np.uint8)
    h_iso = get_isometric_homography(board_bgr.shape[1])

    # 1. Draw 3D Wooden Thickness / Extrusion
    tl, tr, br, bl = ISO_TOP_LEFT, ISO_TOP_RIGHT, ISO_BOTTOM_RIGHT, ISO_BOTTOM_LEFT
    depth = BOARD_EXTRUSION_PX

    # Bottom edge wood panel
    poly_front = np.array([
        [bl[0], bl[1]],
        [br[0], br[1]],
        [br[0], br[1] + depth],
        [bl[0], bl[1] + depth],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [poly_front], COLOR_WOOD_BASE)
    cv2.polylines(canvas, [poly_front], True, COLOR_WOOD_RIM, 2, cv2.LINE_AA)

    # Right edge wood panel
    poly_right = np.array([
        [br[0], br[1]],
        [tr[0], tr[1]],
        [tr[0], tr[1] + depth],
        [br[0], br[1] + depth],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [poly_right], (int(COLOR_WOOD_BASE[0] * 0.8), int(COLOR_WOOD_BASE[1] * 0.8), int(COLOR_WOOD_BASE[2] * 0.8)))
    cv2.polylines(canvas, [poly_right], True, COLOR_WOOD_RIM, 2, cv2.LINE_AA)

    # 2. Warp 2D top-down board felt onto the 3D plane
    warped_board = cv2.warpPerspective(board_bgr, h_iso, (CANVAS_WIDTH, CANVAS_HEIGHT), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(
        np.full(board_bgr.shape[:2], 255, dtype=np.uint8),
        h_iso,
        (CANVAS_WIDTH, CANVAS_HEIGHT),
        flags=cv2.INTER_NEAREST,
    )
    canvas[mask > 0] = warped_board[mask > 0]

    # Board surface border outline
    surface_poly = np.array([tl, tr, br, bl], dtype=np.int32)
    cv2.polylines(canvas, [surface_poly], True, (50, 95, 160), 2, cv2.LINE_AA)

    # 3. Draw 3D Corner Pockets
    size = board_bgr.shape[1]
    for p in pocket_centers(size):
        pu, pv = to_iso_point(p, h_iso)
        pr = int(pocket_radius(size) * 0.9)
        cv2.ellipse(canvas, (pu, pv), (pr, int(pr * 0.52)), 0, 0, 360, COLOR_POCKET_DARK, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (pu, pv), (pr, int(pr * 0.52)), 0, 0, 360, (40, 40, 40), 1, cv2.LINE_AA)

    # 4. Render Clean, Filtered Trajectories (Issue 3 Fix: No random blue scribble)
    is_foul = verdict.is_foul if verdict else False

    if show_trajectories and tracks:
        for t in tracks:
            if len(t.history) < 3:
                continue
            # Calculate total displacement from start to end of track
            start_pt = t.history[0]
            end_pt = t.history[-1]
            displacement = math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1])
            # Filter out stationary centroids and tiny jitter (< 15 px)
            if displacement < 15.0:
                continue

            iso_pts = [to_iso_point(pos, h_iso) for pos in t.history]
            pts_array = np.array(iso_pts, dtype=np.int32).reshape((-1, 1, 2))

            if t.group == "striker":
                # Striker trajectory: Crimson on foul, Gold on valid
                striker_color = (40, 40, 235) if is_foul else (30, 200, 255)
                cv2.polylines(canvas, [pts_array], False, striker_color, 2, cv2.LINE_AA)
            else:
                # Displaced coin trajectory: Subtle thin silver-gray trail
                coin_color = (190, 195, 200)
                cv2.polylines(canvas, [pts_array], False, coin_color, 1, cv2.LINE_AA)

    # 5. Render 3D Coins and Striker
    for det in detections:
        u, v = to_iso_point(det.center, h_iso)
        draw_3d_coin(canvas, (u, v), det.radius, det.kind)

    # 6. Compact Overhead Umpire Header Banner (Issue 4 Fix: Clean, non-oversized)
    banner_bg = (18, 15, 80) if is_foul else (15, 50, 25)
    banner_text = f"SHOT REPLAY: {verdict.result}" if verdict else "3D ISOMETRIC BOARD VIEW"
    cv2.rectangle(canvas, (24, 18), (CANVAS_WIDTH - 24, 52), banner_bg, -1)
    cv2.rectangle(canvas, (24, 18), (CANVAS_WIDTH - 24, 52), (60, 120, 180), 1)
    cv2.putText(canvas, banner_text, (38, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    if verdict and is_foul and verdict.violations:
        primary = verdict.violations[0]
        cv2.putText(canvas, f"Foul: {primary.rule_id} - {primary.name}", (CANVAS_WIDTH - 420, 41),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 255), 1, cv2.LINE_AA)

    # 7. Clean Isometric Legend Box (Issue 4 Fix: Distinguishable color legend)
    legend_x, legend_y = 24, CANVAS_HEIGHT - 38
    cv2.rectangle(canvas, (legend_x, legend_y - 6), (legend_x + 360, legend_y + 24), (20, 25, 35), -1)
    cv2.rectangle(canvas, (legend_x, legend_y - 6), (legend_x + 360, legend_y + 24), (60, 75, 95), 1)

    items = [
        ("Striker", (175, 215, 65)),
        ("White", (225, 238, 248)),
        ("Black", (55, 55, 55)),
        ("Queen", (65, 45, 225)),
    ]
    cur_x = legend_x + 12
    for label, col in items:
        cv2.circle(canvas, (cur_x + 4, legend_y + 9), 5, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (cur_x + 4, legend_y + 9), 5, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, label, (cur_x + 14, legend_y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 225, 230), 1, cv2.LINE_AA)
        cur_x += 85

    # Clean attribution
    cv2.putText(canvas, "FairStrike 3D Perspective Replay", (CANVAS_WIDTH - 250, CANVAS_HEIGHT - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 140, 160), 1, cv2.LINE_AA)

    return canvas
