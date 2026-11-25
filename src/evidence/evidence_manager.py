from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from src import config
from src.board.board_calibration import (
    evaluate_striker_baseline,
    BASELINE_MIN_RATIO,
    BASELINE_MAX_RATIO,
    BASELINE_LATERAL_MIN,
    BASELINE_LATERAL_MAX,
)
from src.objects.detection_common import (
    KIND_COIN_BLACK,
    KIND_COIN_WHITE,
    KIND_QUEEN,
    KIND_STRIKER,
    Detection,
)
from src.rules.rule_engine import Verdict

_COLORS = {
    KIND_STRIKER: (0, 255, 255),
    KIND_COIN_BLACK: (255, 0, 255),
    KIND_COIN_WHITE: (0, 255, 0),
    KIND_QUEEN: (0, 0, 255),
}


def draw_detections(board_bgr: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Draw circles and labels for detected objects on a copy of the board view.

    Also draws the top (P2) and bottom (P1) baseline ROI rectangles so engineers
    can verify that the striker is classified against the correct zones.
    """
    out = board_bgr.copy()
    h, w = out.shape[:2]
    size = w

    # --- Baseline ROI overlays ---
    lat_x1 = int(size * BASELINE_LATERAL_MIN)
    lat_x2 = int(size * BASELINE_LATERAL_MAX)
    top_y1 = int(size * BASELINE_MIN_RATIO)
    top_y2 = int(size * BASELINE_MAX_RATIO)
    bot_y1 = int(size * (1.0 - BASELINE_MAX_RATIO))
    bot_y2 = int(size * (1.0 - BASELINE_MIN_RATIO))
    # Cyan rectangle = P2 (top baseline)
    cv2.rectangle(out, (lat_x1, top_y1), (lat_x2, top_y2), (255, 200, 0), 1)
    cv2.putText(out, "P2 baseline", (lat_x1 + 2, top_y1 + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 200, 0), 1)
    # Orange rectangle = P1 (bottom baseline)
    cv2.rectangle(out, (lat_x1, bot_y1), (lat_x2, bot_y2), (0, 200, 255), 1)
    cv2.putText(out, "P1 baseline", (lat_x1 + 2, bot_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 200, 255), 1)

    for det in detections:
        color = _COLORS.get(det.kind, (255, 255, 255))
        center = (int(round(det.center[0])), int(round(det.center[1])))
        cv2.circle(out, center, int(round(det.radius)), color, 2)
        if det.kind == KIND_STRIKER:
            # Crosshair marker + baseline classification label
            cv2.drawMarker(out, center, color, cv2.MARKER_CROSS, 20, 2)
            diag = evaluate_striker_baseline(det.center, size)
            label = f"striker ({center[0]},{center[1]}) {diag.classification.upper()}"
        else:
            label = det.kind.replace("coin_", "")
        cv2.putText(out, label, (center[0] + 6, center[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return out


def build_evidence_filename(shot_number: int, rule_id: str, timestamp: datetime, extension: str = "jpg") -> str:
    """Example: evidence_shot003_R001_20261003_153045.jpg"""
    return f"evidence_shot{shot_number:03d}_{rule_id}_{timestamp.strftime('%Y%m%d_%H%M%S')}.{extension}"


def unique_path(path: Path) -> Path:
    """If the file already exists, append _2, _3 ... to get a new name (never overwrite)."""
    if not path.exists():
        return path
    counter = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def annotate_evidence(board_bgr: np.ndarray, detections: Sequence[Detection], verdict: Verdict, shot_number: int) -> np.ndarray:
    """Annotate the board view with detections, verdict, and rule information for the evidence record."""
    image = draw_detections(board_bgr, detections)
    items = verdict.violations if verdict.violations else (
        verdict.needs_review_items if hasattr(verdict, "needs_review_items") and verdict.needs_review_items else []
    )
    banner_height = 22 + 20 * max(1, len(items))
    cv2.rectangle(image, (0, 0), (image.shape[1], banner_height), (0, 0, 0), -1)
    if verdict.is_foul:
        text_color = (0, 0, 255)       # Red
    elif getattr(verdict, "is_needs_review", False):
        text_color = (0, 165, 255)     # Amber / Orange
    else:
        text_color = (0, 255, 0)       # Green
    cv2.putText(image, f"Shot {shot_number}: {verdict.result}", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
    for i, outcome in enumerate(items):
        cv2.putText(image, f"{outcome.rule_id} {outcome.name}", (8, 40 + 20 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return image


def save_evidence(
    board_bgr: np.ndarray,
    detections: Sequence[Detection],
    verdict: Verdict,
    game_id: str,
    shot_number: int,
    games_dir: Optional[Path] = None,
    timestamp: Optional[datetime] = None,
) -> Path:
    """Save the evidence image and return its path."""
    base = games_dir or config.GAMES_DIR
    evidence_dir = base / game_id / config.EVIDENCE_DIRNAME
    evidence_dir.mkdir(parents=True, exist_ok=True)
    rule_id = verdict.primary_rule_id or "NONE"
    name = build_evidence_filename(shot_number, rule_id, timestamp or datetime.now())
    path = unique_path(evidence_dir / name)
    image = annotate_evidence(board_bgr, detections, verdict, shot_number)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save the evidence image: {path}")
    return path


def list_evidence(game_id: str, games_dir: Optional[Path] = None) -> list:
    base = games_dir or config.GAMES_DIR
    evidence_dir = base / game_id / config.EVIDENCE_DIRNAME
    if not evidence_dir.is_dir():
        return []
    return sorted(p for p in evidence_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
