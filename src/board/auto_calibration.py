"""
src/board/auto_calibration.py

Automatic, zero-click carrom board calibration and runtime board health monitor
for Live Umpiring.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

from src.board.board_calibration import BOARD_VIEW_SIZE, BoardCalibration, compute_calibration, order_corners
from src.board.board_capture import board_calibrated_path, save_board_frame, save_image
from src.board.board_detection import BoardDetection, _edge_mask, _wood_mask, detect_board
from src.board.board_selection import save_corners
from src.board.board_validator import ValidationResult, validate_board_view


@dataclass(frozen=True)
class AutoCalibrationConfig:
    target_frames: int = 24         # nominal 20-40 frame collection budget
    max_frames: int = 40            # hard frame cap during one calibration cycle
    min_accepted: int = 6           # minimum accepted frames needed to compute median corners
    timeout_sec: float = 10.0       # wall-clock timeout before reporting failure & retrying
    max_corner_spread_px: float = 14.0  # P90 deviation across accepted corners
    preview_pause_sec: float = 1.5  # show "Board locked" warped preview for 1-2s


@dataclass
class AutoCalibrationResult:
    locked: bool
    calibration: Optional[BoardCalibration] = None
    warped_preview: Optional[np.ndarray] = None
    median_corners: Optional[np.ndarray] = None
    corner_spread_px: float = 0.0
    processed_frames: int = 0
    accepted_frames: int = 0
    elapsed_sec: float = 0.0
    reason: str = ""
    debug_overlay: Optional[np.ndarray] = None
    last_raw_frame: Optional[np.ndarray] = None


def corner_spread_px(corners_stack: List[np.ndarray]) -> float:
    """Measure 90th-percentile radial corner deviation around the per-corner median (px)."""
    if len(corners_stack) <= 1:
        return 0.0
    arr = np.stack([order_corners(c) for c in corners_stack], axis=0).astype(np.float64)
    med = np.median(arr, axis=0)
    dists = np.linalg.norm(arr - med[None, :, :], axis=2)  # (N, 4)
    return float(np.percentile(dists, 90))


def _stable_corner_cluster(
    corners_stack: List[np.ndarray], max_deviation_px: float, min_samples: int
) -> Tuple[List[np.ndarray], float]:
    """Select a consensus of repeated board quads, dropping occasional detector outliers."""
    if not corners_stack:
        return [], float("inf")
    arr = np.stack([order_corners(c) for c in corners_stack], axis=0).astype(np.float64)
    best_mask = None
    best_count = 0
    # A medoid is safer than the all-frame median when the detector occasionally locks
    # onto a printed inner rectangle instead of the outer board border.
    for candidate in arr:
        per_corner = np.linalg.norm(arr - candidate[None, :, :], axis=2)
        mask = np.max(per_corner, axis=1) <= max_deviation_px
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask
    if best_mask is None or best_count < min_samples or best_count < (len(arr) + 1) // 2:
        return [], corner_spread_px(corners_stack)
    stable = arr[best_mask]
    spread = corner_spread_px([q for q in stable])
    return [q.astype(np.float32) for q in stable], spread


def classify_calibration_failure(
    frame: Optional[np.ndarray],
    det_result: Optional[BoardDetection] = None,
    val_result: Optional[ValidationResult] = None,
    spread_px: Optional[float] = None,
    max_spread_px: float = 14.0,
) -> str:
    """Return a clear user-facing diagnostic reason when auto-calibration cannot lock."""
    if frame is None or frame.size == 0:
        return "View blocked or camera delivered no frames."

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_mean = float(gray.mean())
    overexposed_frac = float((gray >= 245).mean())

    if gray_mean < 32.0:
        return "View blocked or too dark — uncover phone camera and check laptop screen brightness."
    if gray_mean > 228.0 or overexposed_frac > 0.35:
        return "Too much glare / overexposure on board — tilt laptop screen or reduce ambient reflection."

    if det_result is not None and not det_result.found:
        dbg = det_result.debug_info or {}
        cands = dbg.get("all_candidates") or []
        wood_mask = dbg.get("wood_mask")
        wood_ratio = float((wood_mask > 0).mean()) if wood_mask is not None and wood_mask.size else 0.0
        if cands:
            max_area_ratio = max(float(c.get("area_ratio", 0.0)) for c in cands)
            if 0.0 < max_area_ratio < 0.08:
                return "Board too small in camera frame — move phone closer so the carrom board fills more of the view."
        if wood_ratio < 0.12:
            return "Board not found (screen edge / background dominates) — point phone directly at the carrom board."
        return "Board not found — keep all 4 outer board corners clearly visible with even lighting."

    if val_result is not None and not val_result.valid:
        msg_low = val_result.message.lower()
        if "overexposed" in msg_low:
            return "Too much glare on calibrated board view."
        if "dark" in msg_low:
            return "View blocked or too dark inside detected board region."
        return f"Board validation failed: {val_result.message}"

    if spread_px is not None and spread_px > max_spread_px:
        return f"Detected board corners unstable (spread {spread_px:.1f}px) — hold phone steady."

    return "Board not found — adjust phone position and retry."


def draw_auto_calibration_debug_overlay(
    frame: Optional[np.ndarray],
    det_result: Optional[BoardDetection] = None,
    reason: str = "",
) -> np.ndarray:
    """Build a 3-panel debug overlay: [Best Quad + Corners | Edge Mask | Wood Mask]."""
    if frame is None or frame.size == 0:
        canvas = np.zeros((320, 720, 3), dtype=np.uint8)
        cv2.putText(canvas, reason[:80] or "No camera frame received", (16, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 120, 255), 2)
        return canvas

    panel_w, panel_h = 300, 225
    dbg = (det_result.debug_info if det_result else None) or {}
    wood = dbg.get("wood_mask")
    edges = dbg.get("edge_mask")
    if wood is None:
        small = cv2.resize(frame, (panel_w, panel_h))
        wood = _wood_mask(small)
    if edges is None:
        small = cv2.resize(frame, (panel_w, panel_h))
        edges = _edge_mask(small)

    raw_ann = frame.copy()
    scale = float(dbg.get("scale", 1.0)) or 1.0
    best_q = dbg.get("best_quad_small")
    if det_result is not None and det_result.found and det_result.corners is not None:
        pts = det_result.corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(raw_ann, [pts], True, (0, 255, 0), 3, cv2.LINE_AA)
    elif best_q is not None:
        pts = (np.asarray(best_q) / scale).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(raw_ann, [pts], True, (0, 215, 255), 2, cv2.LINE_AA)

    p1 = cv2.resize(raw_ann, (panel_w, panel_h))
    p2 = cv2.cvtColor(cv2.resize(edges, (panel_w, panel_h)), cv2.COLOR_GRAY2BGR)
    p3 = cv2.cvtColor(cv2.resize(wood, (panel_w, panel_h)), cv2.COLOR_GRAY2BGR)

    cv2.putText(p1, "Best Quad / Camera", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)
    cv2.putText(p2, "Edge Mask", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 0), 2)
    cv2.putText(p3, "Wood / Felt Mask", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 200, 255), 2)

    combined = np.hstack([p1, p2, p3])
    banner = np.full((38, combined.shape[1], 3), (25, 25, 30), dtype=np.uint8)
    cv2.putText(
        banner,
        f"Auto-Calibration Failed: {reason[:95]}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (90, 180, 255),
        1,
    )
    return np.vstack([banner, combined])


class AutoCalibrator:
    """Stateful collector over 20-40 frames computing stable median homography."""

    def __init__(self, cfg: AutoCalibrationConfig = AutoCalibrationConfig()) -> None:
        self.cfg = cfg
        self.accepted_corners: List[np.ndarray] = []
        self.processed_frames: int = 0
        self.last_raw_frame: Optional[np.ndarray] = None
        self.last_accepted_frame: Optional[np.ndarray] = None
        self.last_detection: Optional[BoardDetection] = None
        self.last_validation: Optional[ValidationResult] = None
        self.started_at: float = time.monotonic()

    def step(self, frame: Optional[np.ndarray]) -> None:
        if frame is None or frame.size == 0:
            self.processed_frames += 1
            return
        self.processed_frames += 1
        self.last_raw_frame = frame
        det = detect_board(frame)
        self.last_detection = det
        if not det.found or det.corners is None:
            return
        try:
            cal = compute_calibration(det.corners, BOARD_VIEW_SIZE)
            warped = cal.warp(frame)
            val = validate_board_view(warped)
            self.last_validation = val
            if val.valid:
                self.accepted_corners.append(order_corners(det.corners))
                self.last_accepted_frame = frame
        except Exception:
            return

    def try_lock(self, *, force_finish: bool = False) -> Optional[AutoCalibrationResult]:
        elapsed = time.monotonic() - self.started_at
        timed_out = elapsed >= self.cfg.timeout_sec
        exhausted = self.processed_frames >= self.cfg.max_frames
        # Lock as soon as the minimum stable sample is available. The corner-spread
        # check below still rejects a moving/unstable board, while avoiding a needless
        # wait for the full target frame budget on an already steady camera.
        enough_frames_sampled = self.processed_frames >= self.cfg.min_accepted

        if not force_finish and not enough_frames_sampled and not timed_out:
            return None

        if len(self.accepted_corners) >= self.cfg.min_accepted:
            window = self.accepted_corners[-self.cfg.target_frames:]
            stable_window, spread = _stable_corner_cluster(
                window, self.cfg.max_corner_spread_px, self.cfg.min_accepted
            )
            if stable_window and spread <= self.cfg.max_corner_spread_px:
                median_corners = np.median(
                    np.stack(stable_window, axis=0), axis=0
                ).astype(np.float32)
                try:
                    cal = compute_calibration(median_corners, BOARD_VIEW_SIZE)
                    ref = self.last_accepted_frame if self.last_accepted_frame is not None else self.last_raw_frame
                    warped = cal.warp(ref) if ref is not None else None
                    val = validate_board_view(warped) if warped is not None else ValidationResult(True, 1.0, "OK")
                    if val.valid:
                        return AutoCalibrationResult(
                            locked=True,
                            calibration=cal,
                            warped_preview=warped,
                            median_corners=order_corners(median_corners),
                            corner_spread_px=round(spread, 2),
                            processed_frames=self.processed_frames,
                            accepted_frames=len(stable_window),
                            elapsed_sec=round(elapsed, 2),
                            reason="Board locked",
                            last_raw_frame=ref,
                        )
                    self.last_validation = val
                except ValueError:
                    pass
            elif not force_finish and not timed_out and not exhausted:
                # Corner spread too high; keep collecting more recent frames up to timeout/max_frames
                return None

        if not force_finish and not timed_out and not exhausted:
            return None

        spread = corner_spread_px(self.accepted_corners) if len(self.accepted_corners) > 1 else None
        reason = classify_calibration_failure(
            self.last_raw_frame,
            self.last_detection,
            self.last_validation,
            spread_px=spread,
            max_spread_px=self.cfg.max_corner_spread_px,
        )
        overlay = draw_auto_calibration_debug_overlay(self.last_raw_frame, self.last_detection, reason)
        return AutoCalibrationResult(
            locked=False,
            corner_spread_px=round(spread or 0.0, 2),
            processed_frames=self.processed_frames,
            accepted_frames=len(self.accepted_corners),
            elapsed_sec=round(elapsed, 2),
            reason=reason,
            debug_overlay=overlay,
            last_raw_frame=self.last_raw_frame,
        )


def auto_calibrate_from_frames(
    frames: Iterable[np.ndarray],
    cfg: AutoCalibrationConfig = AutoCalibrationConfig(),
) -> AutoCalibrationResult:
    """Run deterministic auto-calibration over an iterable of frames (used in tests & replay)."""
    calibrator = AutoCalibrator(cfg)
    for frame in frames:
        calibrator.step(frame)
        res = calibrator.try_lock(force_finish=False)
        if res is not None:
            return res
    final = calibrator.try_lock(force_finish=True)
    if final is not None:
        return final
    reason = classify_calibration_failure(calibrator.last_raw_frame, calibrator.last_detection, calibrator.last_validation)
    return AutoCalibrationResult(
        locked=False,
        processed_frames=calibrator.processed_frames,
        accepted_frames=len(calibrator.accepted_corners),
        reason=reason,
        debug_overlay=draw_auto_calibration_debug_overlay(calibrator.last_raw_frame, calibrator.last_detection, reason),
        last_raw_frame=calibrator.last_raw_frame,
    )


def auto_calibrate_from_camera(
    manager: Any,
    cfg: AutoCalibrationConfig = AutoCalibrationConfig(),
    frame_hook: Optional[Callable[[np.ndarray, int, int], None]] = None,
) -> AutoCalibrationResult:
    """Collect 20-40 frames from a started CameraManager/WorkerCamera and lock median homography."""
    calibrator = AutoCalibrator(cfg)
    deadline = time.monotonic() + cfg.timeout_sec

    while calibrator.processed_frames < cfg.max_frames and time.monotonic() < deadline:
        if hasattr(manager, "read_pending_frames"):
            batch = manager.read_pending_frames(max_batch=8)
            if not batch:
                f = manager.read_frame()
                batch = [f] if f is not None else []
        else:
            f = manager.read_frame()
            batch = [f] if f is not None else []

        if not batch:
            time.sleep(0.03)
            continue

        for frame in batch:
            calibrator.step(frame)
            if frame_hook is not None:
                frame_hook(frame, calibrator.processed_frames, len(calibrator.accepted_corners))
            res = calibrator.try_lock(force_finish=False)
            if res is not None:
                return res
            if calibrator.processed_frames >= cfg.max_frames or time.monotonic() >= deadline:
                break

    final = calibrator.try_lock(force_finish=True)
    if final is not None:
        return final
    reason = classify_calibration_failure(calibrator.last_raw_frame, calibrator.last_detection, calibrator.last_validation)
    return AutoCalibrationResult(
        locked=False,
        processed_frames=calibrator.processed_frames,
        accepted_frames=len(calibrator.accepted_corners),
        reason=reason,
        debug_overlay=draw_auto_calibration_debug_overlay(calibrator.last_raw_frame, calibrator.last_detection, reason),
        last_raw_frame=calibrator.last_raw_frame,
    )


def persist_locked_calibration(
    result: AutoCalibrationResult,
    game_id: str,
    games_dir: Optional[Any] = None,
) -> None:
    if not result.locked or result.calibration is None:
        return
    if result.last_raw_frame is not None:
        save_board_frame(result.last_raw_frame, game_id, games_dir=games_dir)
    if result.median_corners is not None:
        save_corners(game_id, result.median_corners, games_dir=games_dir)
    if result.warped_preview is not None:
        save_image(result.warped_preview, board_calibrated_path(game_id, games_dir=games_dir))


@dataclass
class HealthCheckState:
    should_recalibrate: bool = False
    board_valid: bool = True
    invalid_duration_sec: float = 0.0
    message: str = "OK"


class BoardHealthMonitor:
    """Lightweight periodic board_validator check during play without silent recalibration."""

    def __init__(self, check_every_n_frames: int = 5, loss_pause_seconds: float = 2.5) -> None:
        self.check_every_n_frames = max(1, int(check_every_n_frames))
        self.loss_pause_seconds = max(0.5, float(loss_pause_seconds))
        self._frame_count: int = 0
        self._invalid_since: Optional[float] = None
        self._last_valid: bool = True
        self._last_message: str = "OK"

    def reset(self) -> None:
        self._frame_count = 0
        self._invalid_since = None
        self._last_valid = True
        self._last_message = "OK"

    def observe(
        self,
        warped_board: np.ndarray,
        now_monotonic: Optional[float] = None,
    ) -> HealthCheckState:
        self._frame_count += 1
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        if self._last_valid and (self._frame_count % self.check_every_n_frames != 0):
            return HealthCheckState(False, True, 0.0, self._last_message)

        val = validate_board_view(warped_board)
        if val.valid:
            self._invalid_since = None
            self._last_valid = True
            self._last_message = val.message
            return HealthCheckState(False, True, 0.0, val.message)

        self._last_valid = False
        self._last_message = val.message
        if self._invalid_since is None:
            self._invalid_since = now
        lost_for = max(0.0, now - self._invalid_since)
        return HealthCheckState(
            should_recalibrate=(lost_for >= self.loss_pause_seconds),
            board_valid=False,
            invalid_duration_sec=round(lost_for, 2),
            message=val.message,
        )


CALIBRATION_STATUS_OK = "Calibration OK"
CALIBRATION_STATUS_REFINING = "Refining"
CALIBRATION_STATUS_RECALIBRATING = "Re-calibrating"
CALIBRATION_STATUS_LOST = "Lost"


def _wood_mask_fraction(warped_board: np.ndarray) -> float:
    if warped_board is None or warped_board.size == 0:
        return 0.0
    hsv = cv2.cvtColor(warped_board, cv2.COLOR_BGR2HSV)
    wood = cv2.inRange(hsv, np.array([3, 25, 70], np.uint8), np.array([40, 230, 240], np.uint8))
    felt = cv2.inRange(hsv, np.array([35, 25, 50], np.uint8), np.array([85, 230, 240], np.uint8))
    return float(cv2.bitwise_or(wood, felt).sum()) / (255.0 * warped_board.shape[0] * warped_board.shape[1])


def detect_hand_occlusion(
    warped_board: Optional[np.ndarray],
    baseline_wood_fraction: Optional[float] = None,
) -> bool:
    """Return True when a hand/arm or large foreground shadow likely covers part of the board."""
    if warped_board is None or warped_board.size == 0:
        return True
    h, w = warped_board.shape[:2]
    inner = warped_board[int(h * 0.12): int(h * 0.88), int(w * 0.12): int(w * 0.88)]
    if inner.size == 0:
        return True
    inner_wood = _wood_mask_fraction(inner)
    if baseline_wood_fraction is not None and (baseline_wood_fraction - inner_wood) > 0.14:
        return True
    if inner_wood < 0.42:
        return True
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    dark_frac = float((hsv[:, :, 2] < 38).mean())
    if dark_frac > 0.18:
        return True
    return False


@dataclass(frozen=True)
class ContinuousCalibrationConfig:
    refine_every_n_frames: int = 15
    health_check_every_n_frames: int = 5
    smoothing_alpha: float = 0.25
    max_small_shift_px: float = 12.0
    large_shift_px: float = 20.0
    large_shift_confirmations: int = 2
    max_settled_speed_px: float = 2.0
    loss_pause_seconds: float = 2.5
    relock_target_frames: int = 16
    relock_max_frames: int = 36
    relock_min_accepted: int = 5
    relock_timeout_sec: float = 10.0


@dataclass
class ContinuousCalibrationStepResult:
    calibration: BoardCalibration
    status: str  # Calibration OK | Refining | Re-calibrating | Lost
    freeze_verdicts: bool = False
    board_valid: bool = True
    message: str = "Board locked"
    corner_delta_px: float = 0.0
    updated_corners: bool = False
    relock_progress: Tuple[int, int] = (0, 0)


class ContinuousCalibrationManager:
    """
    Maintains a locked homography across a full match:
      - Periodically refines settled corners with exponential smoothing (small drift only).
      - Never refines during shots, piece motion, or hand occlusion.
      - Re-runs full AutoCalibrator cleanly on sustained large camera shifts.
      - Marks status 'Lost' and freezes verdicts when board disappears for >= loss_pause_seconds.
    """

    def __init__(
        self,
        initial_calibration: BoardCalibration,
        cfg: ContinuousCalibrationConfig = ContinuousCalibrationConfig(),
    ) -> None:
        self.cfg = cfg
        self.calibration: BoardCalibration = initial_calibration
        self.status: str = CALIBRATION_STATUS_OK
        self.frame_count: int = 0
        self._baseline_wood_frac: Optional[float] = None
        self._invalid_since: Optional[float] = None
        self._large_shift_streak: int = 0
        self._relock_calibrator: Optional[AutoCalibrator] = None
        self._lost_mode: bool = False

    def reset_with_calibration(self, calibration: BoardCalibration) -> None:
        self.calibration = calibration
        self.status = CALIBRATION_STATUS_OK
        self._baseline_wood_frac = None
        self._invalid_since = None
        self._large_shift_streak = 0
        self._relock_calibrator = None
        self._lost_mode = False

    def _start_relock(self, raw_frame: np.ndarray, reason: str) -> ContinuousCalibrationStepResult:
        relock_cfg = AutoCalibrationConfig(
            target_frames=self.cfg.relock_target_frames,
            max_frames=self.cfg.relock_max_frames,
            min_accepted=self.cfg.relock_min_accepted,
            timeout_sec=self.cfg.relock_timeout_sec,
            preview_pause_sec=0.0,
        )
        self._relock_calibrator = AutoCalibrator(relock_cfg)
        self._relock_calibrator.step(raw_frame)
        self.status = CALIBRATION_STATUS_RECALIBRATING
        return ContinuousCalibrationStepResult(
            calibration=self.calibration,
            status=self.status,
            freeze_verdicts=True,
            board_valid=False,
            message=reason,
            relock_progress=(
                len(self._relock_calibrator.accepted_corners),
                self.cfg.relock_target_frames,
            ),
        )

    def _step_relock(self, raw_frame: np.ndarray, now: float) -> ContinuousCalibrationStepResult:
        assert self._relock_calibrator is not None
        self._relock_calibrator.step(raw_frame)
        res = self._relock_calibrator.try_lock(force_finish=False)
        if res is None:
            # Also check if we've been lost beyond loss_pause_seconds with zero accepted frames
            if (
                self._invalid_since is not None
                and (now - self._invalid_since) >= self.cfg.loss_pause_seconds
                and len(self._relock_calibrator.accepted_corners) == 0
            ):
                self._lost_mode = True
                self.status = CALIBRATION_STATUS_LOST
                return ContinuousCalibrationStepResult(
                    calibration=self.calibration,
                    status=CALIBRATION_STATUS_LOST,
                    freeze_verdicts=True,
                    board_valid=False,
                    message="Board lost — hold phone steady facing the carrom board to resume.",
                )
            self.status = CALIBRATION_STATUS_RECALIBRATING
            return ContinuousCalibrationStepResult(
                calibration=self.calibration,
                status=CALIBRATION_STATUS_RECALIBRATING,
                freeze_verdicts=True,
                board_valid=False,
                message=(
                    f"Re-calibrating ({len(self._relock_calibrator.accepted_corners)}/"
                    f"{self.cfg.relock_min_accepted} valid frames)..."
                ),
                relock_progress=(
                    len(self._relock_calibrator.accepted_corners),
                    self.cfg.relock_target_frames,
                ),
            )

        if res.locked and res.calibration is not None:
            self.reset_with_calibration(res.calibration)
            return ContinuousCalibrationStepResult(
                calibration=self.calibration,
                status=CALIBRATION_STATUS_OK,
                freeze_verdicts=False,
                board_valid=True,
                message="Re-calibrated & locked",
                updated_corners=True,
            )

        # Re-lock failed (timeout / max_frames): drop to Lost so user sees clear pause & auto-retries
        self._relock_calibrator = None
        self._lost_mode = True
        self.status = CALIBRATION_STATUS_LOST
        return ContinuousCalibrationStepResult(
            calibration=self.calibration,
            status=CALIBRATION_STATUS_LOST,
            freeze_verdicts=True,
            board_valid=False,
            message=f"Lost: {res.reason}",
        )

    def step(
        self,
        raw_frame: np.ndarray,
        *,
        warped_board: Optional[np.ndarray] = None,
        fsm_state: str = "READY",
        max_speed: float = 0.0,
        now_monotonic: Optional[float] = None,
    ) -> ContinuousCalibrationStepResult:
        self.frame_count += 1
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)

        if raw_frame is None or raw_frame.size == 0:
            if self._invalid_since is None:
                self._invalid_since = now
            lost_for = now - self._invalid_since
            self.status = CALIBRATION_STATUS_LOST if lost_for >= self.cfg.loss_pause_seconds else self.status
            return ContinuousCalibrationStepResult(
                calibration=self.calibration,
                status=self.status,
                freeze_verdicts=(self.status in (CALIBRATION_STATUS_LOST, CALIBRATION_STATUS_RECALIBRATING)),
                board_valid=False,
                message="Empty camera frame.",
            )

        # If currently recovering via full re-lock, step the calibrator first
        if self._relock_calibrator is not None:
            return self._step_relock(raw_frame, now)

        # If currently paused in LOST mode, probe periodically for board return -> Re-calibrating
        if self._lost_mode:
            det = detect_board(raw_frame)
            if det.found and det.corners is not None:
                try:
                    test_cal = compute_calibration(det.corners, self.calibration.size)
                    if validate_board_view(test_cal.warp(raw_frame)).valid:
                        self._lost_mode = False
                        return self._start_relock(raw_frame, "Board returned — re-calibrating...")
                except ValueError:
                    pass
            return ContinuousCalibrationStepResult(
                calibration=self.calibration,
                status=CALIBRATION_STATUS_LOST,
                freeze_verdicts=True,
                board_valid=False,
                message="Board lost — umpiring paused until board is visible.",
            )

        cur_warped = warped_board if warped_board is not None else self.calibration.warp(raw_frame)

        # 1. Check current warped board validity
        check_due = (
            self.frame_count % self.cfg.health_check_every_n_frames == 0
            or self._invalid_since is not None
        )
        cur_valid = True
        cur_val_msg = "OK"
        if check_due:
            val = validate_board_view(cur_warped)
            cur_valid = val.valid
            cur_val_msg = val.message
            if cur_valid:
                self._invalid_since = None
                h, w = cur_warped.shape[:2]
                inner = cur_warped[int(h * 0.12): int(h * 0.88), int(w * 0.12): int(w * 0.88)]
                wf = _wood_mask_fraction(inner) if inner.size else 0.0
                if self._baseline_wood_frac is None and not detect_hand_occlusion(cur_warped, None):
                    self._baseline_wood_frac = wf
            else:
                if self._invalid_since is None:
                    self._invalid_since = now
                lost_for = now - self._invalid_since
                if lost_for >= self.cfg.loss_pause_seconds:
                    # Check if a moved valid board is visible -> Re-calibrating, else Lost
                    det = detect_board(raw_frame)
                    if det.found and det.corners is not None:
                        try:
                            moved_cal = compute_calibration(det.corners, self.calibration.size)
                            if validate_board_view(moved_cal.warp(raw_frame)).valid:
                                return self._start_relock(raw_frame, "Phone shifted — re-calibrating...")
                        except ValueError:
                            pass
                    self._lost_mode = True
                    self.status = CALIBRATION_STATUS_LOST
                    return ContinuousCalibrationStepResult(
                        calibration=self.calibration,
                        status=CALIBRATION_STATUS_LOST,
                        freeze_verdicts=True,
                        board_valid=False,
                        message=f"Lost ({cur_val_msg})",
                    )

        # 2. Periodic background detection (every N frames)
        if self.frame_count % self.cfg.refine_every_n_frames != 0:
            self.status = CALIBRATION_STATUS_OK
            return ContinuousCalibrationStepResult(
                calibration=self.calibration,
                status=CALIBRATION_STATUS_OK,
                freeze_verdicts=False,
                board_valid=cur_valid,
                message="Calibration OK" if cur_valid else cur_val_msg,
            )

        # Guard: NEVER refine corners during active shot, piece movement, or hand occlusion
        is_settled = (
            fsm_state == "READY"
            and float(max_speed) <= self.cfg.max_settled_speed_px
            and cur_valid
            and not detect_hand_occlusion(cur_warped, self._baseline_wood_frac)
        )
        if not is_settled and cur_valid:
            # Allow large shift check ONLY if current warp is already broken; when current warp is fine
            # during shot/hand occlusion, do NOT adjust or reset corners.
            self.status = CALIBRATION_STATUS_OK
            return ContinuousCalibrationStepResult(
                calibration=self.calibration,
                status=CALIBRATION_STATUS_OK,
                freeze_verdicts=False,
                board_valid=True,
                message="Calibration OK (locked during activity/occlusion)",
            )

        det = detect_board(raw_frame)
        if not det.found or det.corners is None:
            self._large_shift_streak = 0
            self.status = CALIBRATION_STATUS_OK
            return ContinuousCalibrationStepResult(
                calibration=self.calibration,
                status=CALIBRATION_STATUS_OK,
                freeze_verdicts=False,
                board_valid=cur_valid,
                message="Calibration OK",
            )

        cand_corners = order_corners(det.corners)
        try:
            cand_cal = compute_calibration(cand_corners, self.calibration.size)
        except ValueError:
            self._large_shift_streak = 0
            self.status = CALIBRATION_STATUS_OK
            return ContinuousCalibrationStepResult(
                calibration=self.calibration,
                status=CALIBRATION_STATUS_OK,
                freeze_verdicts=False,
                board_valid=cur_valid,
                message="Calibration OK",
            )

        cand_val = validate_board_view(cand_cal.warp(raw_frame))
        if not cand_val.valid:
            self._large_shift_streak = 0
            self.status = CALIBRATION_STATUS_OK
            return ContinuousCalibrationStepResult(
                calibration=self.calibration,
                status=CALIBRATION_STATUS_OK,
                freeze_verdicts=False,
                board_valid=cur_valid,
                message="Calibration OK",
            )

        locked_corners = order_corners(self.calibration.corners)
        corner_dists = np.linalg.norm(cand_corners - locked_corners, axis=1)
        max_shift = float(np.max(corner_dists))

        # Large shift (camera moved)
        if max_shift >= self.cfg.large_shift_px:
            self._large_shift_streak += 1
            if not cur_valid or self._large_shift_streak >= self.cfg.large_shift_confirmations:
                self._large_shift_streak = 0
                return self._start_relock(
                    raw_frame,
                    f"Camera shift detected ({max_shift:.1f} px) — re-calibrating...",
                )
            self.status = CALIBRATION_STATUS_OK
            return ContinuousCalibrationStepResult(
                calibration=self.calibration,
                status=CALIBRATION_STATUS_OK,
                freeze_verdicts=False,
                board_valid=cur_valid,
                message="Calibration OK",
                corner_delta_px=round(max_shift, 2),
            )

        self._large_shift_streak = 0

        # Small drift: apply exponential smoothing only when settled & small
        if is_settled and max_shift <= self.cfg.max_small_shift_px:
            if max_shift >= 0.3:
                alpha = self.cfg.smoothing_alpha
                smoothed = ((1.0 - alpha) * locked_corners + alpha * cand_corners).astype(np.float32)
                try:
                    new_cal = compute_calibration(smoothed, self.calibration.size)
                    if validate_board_view(new_cal.warp(raw_frame)).valid:
                        self.calibration = new_cal
                        self.status = CALIBRATION_STATUS_REFINING
                        return ContinuousCalibrationStepResult(
                            calibration=self.calibration,
                            status=CALIBRATION_STATUS_REFINING,
                            freeze_verdicts=False,
                            board_valid=True,
                            message=f"Refining ({max_shift:.1f} px smoothed)",
                            corner_delta_px=round(max_shift, 2),
                            updated_corners=True,
                        )
                except ValueError:
                    pass

        self.status = CALIBRATION_STATUS_OK
        return ContinuousCalibrationStepResult(
            calibration=self.calibration,
            status=CALIBRATION_STATUS_OK,
            freeze_verdicts=False,
            board_valid=cur_valid,
            message="Calibration OK",
            corner_delta_px=round(max_shift, 2),
        )
