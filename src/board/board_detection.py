"""
FairStrike - board_detection.py
Automatic board detection (classical OpenCV): grayscale -> blur -> Canny -> morphology ->
contours -> polygon approximation -> rectangularity/aspect ratio, plus wood-colour mask.

LIMITATIONS (honest):
- The outer panel, table, or rectangles inside the board can cause confusion.
- Confidence is a heuristic score, not an accuracy percentage.
- When detection is unreliable, use manual corner selection (board_selection.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.board.board_calibration import order_corners

MAX_WORKING_SIDE = 640
MIN_ACCEPT_SCORE = 0.60
MIN_CANDIDATE_AREA_RATIO = 0.030
MIN_WOOD_FRACTION = 0.35


@dataclass
class BoardDetection:
    """Result of board detection."""

    found: bool
    corners: Optional[np.ndarray]  # (4,2) ordered, original frame coordinates
    confidence: float
    method: str
    message: str
    candidates_count: int = 0
    debug_info: Optional[dict] = None


def _wood_mask(bgr: np.ndarray) -> np.ndarray:
    """Mask of wooden/beige board-like colour or green felt (HSV).

    Accommodates:
      - Standard wood / beige (digital screens under phone camera lighting: H=3..40, V>=55)
      - Green felt / baize carrom boards (H=35..85, V>=45)
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    wood = cv2.inRange(hsv, (3, 10, 55), (40, 245, 255))
    felt = cv2.inRange(hsv, (35, 20, 45), (85, 245, 255))
    mask = cv2.bitwise_or(wood, felt)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)


def _edge_mask(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)


def _side_lengths(quad: np.ndarray) -> List[float]:
    return [float(np.linalg.norm(quad[i] - quad[(i + 1) % 4])) for i in range(4)]


def _squareness(quad: np.ndarray) -> float:
    s = _side_lengths(quad)
    width, height = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
    return min(width, height) / max(width, height) if max(width, height) > 0 else 0.0


def _quad_from_contour(contour: np.ndarray) -> Optional[np.ndarray]:
    """Convert a contour to a 4-corner shape (approxPolyDP with progressive epsilon, otherwise minAreaRect)."""
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None
    for eps in (0.015, 0.020, 0.028, 0.038, 0.050):
        approx = cv2.approxPolyDP(contour, eps * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    rect_area = cv2.contourArea(box)
    if rect_area > 0 and cv2.contourArea(contour) / rect_area > 0.80:
        return box.astype(np.float32)
    return None


def _score_quad(quad: np.ndarray, contour: np.ndarray, wood: np.ndarray, image_area: float) -> float:
    area = cv2.contourArea(quad)
    ratio = area / image_area
    if ratio < MIN_CANDIDATE_AREA_RATIO or ratio > 0.96:
        return 0.0
    squareness = _squareness(quad)
    if squareness < 0.58:
        return 0.0
    rectangularity = min(1.0, cv2.contourArea(contour) / area) if area > 0 else 0.0
    mask = np.zeros(wood.shape, np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    wood_fraction = float((wood[mask > 0] > 0).mean()) if mask.any() else 0.0
    # A neat red/background panel is still a rectangle. Require actual wood-like colour
    # so shape alone cannot promote it to a board candidate.
    if wood_fraction < MIN_WOOD_FRACTION:
        return 0.0
    return 0.45 * rectangularity + 0.30 * squareness + 0.25 * wood_fraction


def _best_quad(mask: np.ndarray, wood: np.ndarray, mode: int) -> Tuple[float, Optional[np.ndarray], List[dict]]:
    contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)
    image_area = float(mask.shape[0] * mask.shape[1])
    best_score, best_quad = 0.0, None
    candidates_info = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_CANDIDATE_AREA_RATIO * image_area:
            continue
        quad = _quad_from_contour(contour)
        if quad is None:
            continue
        score = _score_quad(quad, contour, wood, image_area)
        candidates_info.append({
            "contour": contour,
            "quad": quad,
            "score": score,
            "area_ratio": area / image_area,
            "squareness": _squareness(quad),
        })
        if score > best_score:
            best_score, best_quad = score, quad
    return best_score, best_quad, candidates_info


def _normalize_fitline_result(fit_res) -> Tuple[float, float, float, float]:
    """Normalize cv2.fitLine return value across OpenCV 4.x ((4,1)) and 5.x ((4,))."""
    flat = np.asarray(fit_res, dtype=np.float64).reshape(-1)
    if flat.size < 4:
        raise ValueError(f"Expected 4 values from cv2.fitLine, got shape {np.shape(fit_res)}")
    vx, vy, x0, y0 = float(flat[0]), float(flat[1]), float(flat[2]), float(flat[3])
    return vx, vy, x0, y0


def _fit_line_segment(points: np.ndarray, span: float) -> Optional[np.ndarray]:
    """Fit a line through 2D points using cv2.fitLine (4.x & 5.x safe) and return [x1,y1,x2,y2]."""
    if points is None or len(points) < 2:
        return None
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    vx, vy, x0, y0 = _normalize_fitline_result(
        cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
    )
    norm = float(np.hypot(vx, vy))
    if norm < 1e-6:
        return None
    vx /= norm
    vy /= norm
    half = max(100.0, float(span))
    return np.array([x0 - vx * half, y0 - vy * half, x0 + vx * half, y0 + vy * half], dtype=np.float32)


def _line_intersection(first: np.ndarray, second: np.ndarray) -> Optional[np.ndarray]:
    """Intersection of two (x1, y1, x2, y2) lines, or None when nearly parallel."""
    p = first[:2].astype(np.float64)
    r = first[2:].astype(np.float64) - p
    q = second[:2].astype(np.float64)
    s = second[2:].astype(np.float64) - q
    denominator = float(np.cross(r, s))
    if abs(denominator) < 1e-6:
        return None
    return (p + r * (np.cross(q - p, s) / denominator)).astype(np.float32)


def _refine_outer_edges(frame: np.ndarray, candidate: np.ndarray) -> Optional[np.ndarray]:
    """Extend a board-like inner contour to nearby, edge-supported outer board lines.

    Digital board frames often have an outer wooden border around a clearly detected
    inner playing rectangle. Hough segments let us recover that border without adding
    a fixed pixel padding, which would distort boards at other image sizes.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20,
                            minLineLength=max(25, int(min(frame.shape[:2]) * 0.07)), maxLineGap=15)
    if lines is None:
        return None

    corners = order_corners(candidate)
    centre = corners.mean(axis=0)
    selected = []
    for index in range(4):
        start = corners[index]
        end = corners[(index + 1) % 4]
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length < 1:
            return None
        direction /= length
        outward = np.array([-direction[1], direction[0]], dtype=np.float32)
        if np.dot(outward, (start + end) / 2 - centre) < 0:
            outward *= -1

        candidates = []
        midpoint = (start + end) / 2
        for raw_line in lines[:, 0]:
            line = raw_line.astype(np.float32)
            segment = line[2:] - line[:2]
            segment_length = float(np.linalg.norm(segment))
            if segment_length == 0:
                continue
            segment /= segment_length
            if abs(float(np.cross(direction, segment))) > 0.18:
                continue
            line_midpoint = (line[:2] + line[2:]) / 2
            offset = float(np.dot(line_midpoint - midpoint, outward))
            if not 0 <= offset <= 25:
                continue
            projection = [float(np.dot(point - start, direction)) for point in (line[:2], line[2:])]
            if max(projection) < -25 or min(projection) > length + 25:
                continue
            candidates.append((offset, segment_length, line))
        if not candidates:
            return None
        # Keep the furthest supported outer edge plus parallel segments in a tight outer band,
        # then fit a clean line across their endpoints via cv2.fitLine (OpenCV 4.x & 5.x safe).
        best_offset, _, best_seg = max(candidates, key=lambda item: (item[0], item[1]))
        band_segs = [seg for off, _, seg in candidates if off >= best_offset - 3.5]
        pts = np.vstack([seg.reshape(2, 2) for seg in band_segs])
        fitted = _fit_line_segment(pts, span=max(frame.shape[:2]) * 1.5)
        if fitted is not None:
            seg_dir = fitted[2:] - fitted[:2]
            seg_len = float(np.linalg.norm(seg_dir))
            if seg_len > 1e-6 and abs(float(np.cross(direction, seg_dir / seg_len))) <= 0.20:
                selected.append(fitted)
                continue
        selected.append(best_seg)

    refined = np.array([
        _line_intersection(selected[index - 1], selected[index])
        for index in range(4)
    ], dtype=np.float32)
    if any(point is None for point in refined) or not cv2.isContourConvex(refined.reshape(-1, 1, 2)):
        return None
    candidate_area = cv2.contourArea(corners)
    refined_area = cv2.contourArea(refined)
    if candidate_area <= 0 or not candidate_area <= refined_area <= candidate_area * 1.8:
        return None
    return order_corners(refined)


def detect_board(frame: np.ndarray) -> BoardDetection:
    """Find the board in a frame. Result has found/corners/confidence/method/message."""
    if frame is None or frame.size == 0:
        return BoardDetection(False, None, 0.0, "none", "The frame is empty.")

    height, width = frame.shape[:2]
    scale = min(1.0, MAX_WORKING_SIDE / max(height, width))
    small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame

    wood = _wood_mask(small)
    edges = _edge_mask(small)
    options = [
        ("wood_color", wood, cv2.RETR_EXTERNAL),
        ("wood_color_all", wood, cv2.RETR_LIST),
        ("edges", edges, cv2.RETR_LIST),
    ]
    best_score, best_quad, best_method = 0.0, None, "none"
    all_candidates: List[dict] = []
    for method, mask, mode in options:
        score, quad, candidates = _best_quad(mask, wood, mode)
        for c in candidates:
            c["method"] = method
            all_candidates.append(c)
        if quad is not None and score > best_score:
            best_score, best_quad, best_method = score, quad, method

    if best_quad is not None:
        refined = _refine_outer_edges(small, best_quad)
        if refined is not None:
            contour = refined.astype(np.int32).reshape(-1, 1, 2)
            refined_score = _score_quad(refined, contour, wood, float(small.shape[0] * small.shape[1]))
            # Keep the original candidate unless the expanded boundary has equally
            # convincing wood and geometry evidence.
            if refined_score >= max(MIN_ACCEPT_SCORE, best_score - 0.08):
                best_score, best_quad = refined_score, refined
                best_method = f"{best_method}+refined"

    debug_info = {
        "scale": scale,
        "best_score": round(best_score, 3),
        "best_method": best_method,
        "candidates_count": len(all_candidates),
        "all_candidates": all_candidates,
        "best_quad_small": best_quad.copy() if best_quad is not None else None,
        "wood_mask": wood,
        "edge_mask": edges,
    }

    if best_quad is None or best_score < MIN_ACCEPT_SCORE:
        rejection_reason = (
            f"No candidate contour met the acceptance score (best was {best_score:.2f}, need {MIN_ACCEPT_SCORE:.2f})."
            if best_quad is not None else
            f"No valid rectangular candidate contour found among {len(all_candidates)} candidates."
        )
        return BoardDetection(
            False, None, round(best_score, 3), best_method,
            f"Carrom board not detected. {rejection_reason} Please adjust camera position or board lighting.",
            candidates_count=len(all_candidates),
            debug_info=debug_info,
        )

    corners = order_corners(best_quad / scale)
    return BoardDetection(
        True, corners, round(best_score, 3), best_method,
        f"Board candidate found ({best_method}, score {best_score:.2f}). Please verify corners in preview.",
        candidates_count=len(all_candidates),
        debug_info=debug_info,
    )


def draw_board_detection_debug(
    frame: np.ndarray,
    result: BoardDetection,
) -> np.ndarray:
    """Create a comprehensive debug visualization of board detection."""
    out = frame.copy()
    h, w = out.shape[:2]
    debug = getattr(result, "debug_info", None) or {}
    scale = debug.get("scale", 1.0)
    candidates = debug.get("all_candidates", [])

    # 1. Draw candidate quads in light cyan (scaled back to original frame)
    for cand in candidates[:8]:
        q = cand.get("quad")
        if q is not None:
            q_orig = (q / scale).astype(np.int32)
            cv2.polylines(out, [q_orig], True, (255, 200, 50), 1)

    # 2. Draw selected board contour and bounding box
    if result.found and result.corners is not None:
        pts = result.corners.astype(np.int32)
        # Bounding box
        x, y, bw, bh = cv2.boundingRect(pts)
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(out, f"Bounding Box: {bw}x{bh}px", (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

        # Selected board contour in thick green
        cv2.polylines(out, [pts], True, (0, 255, 0), 3, cv2.LINE_AA)

        # Corner markers + coordinates
        labels = ["TL", "TR", "BR", "BL"]
        colors = [(0, 255, 0), (255, 200, 0), (0, 165, 255), (0, 255, 255)]
        for i, (pt, label, col) in enumerate(zip(result.corners, labels, colors)):
            px, py = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(out, (px, py), 6, col, -1)
            cv2.circle(out, (px, py), 9, (0, 0, 0), 1)
            cv2.putText(out, f"{label} ({px},{py})", (px + 8, py - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2)
            cv2.putText(out, f"{label} ({px},{py})", (px + 8, py - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

    # 3. Top Banner with diagnostic details
    banner_h = 56
    cv2.rectangle(out, (0, 0), (w, banner_h), (25, 25, 25), -1)
    status_color = (0, 255, 0) if result.found else (0, 0, 255)
    status_str = f"BOARD DETECTED (Score: {result.confidence:.2f}, {result.method})" if result.found else "BOARD NOT DETECTED"
    cv2.putText(out, status_str, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)
    cv2.putText(out, result.message[:80], (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)

    return out

