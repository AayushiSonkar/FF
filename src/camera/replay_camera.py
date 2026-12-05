"""
FairStrike - replay_camera.py
Deterministic recorded-video & frame-sequence replay camera + accuracy evaluator.

Allows the exact camera -> calibration -> detection -> tracking -> shot -> rule ->
scoring -> turn-management pipeline to be executed repeatedly on recorded video files
or sequential image folders / numpy frame buffers without requiring a live camera.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.camera.camera_manager import FrameStatus


@dataclass
class ExpectedShot:
    """Manual ground-truth specification for one shot inside a replay sequence."""

    shooter: str  # "player1" or "player2"
    verdict: str  # "VALID", "FOUL", or "NEEDS_REVIEW"
    pocketed_coins: List[str] = field(default_factory=list)
    score_p1_after: Optional[int] = None
    score_p2_after: Optional[int] = None
    next_turn: Optional[str] = None
    rule_id: str = ""


class ReplayCamera:
    """Deterministic frame source replaying recorded video or image sequences."""

    def __init__(
        self,
        source: Union[str, Path, Sequence[np.ndarray]],
        fps: float = 30.0,
    ) -> None:
        self.source = source
        self.target_fps = max(1.0, float(fps))
        self.backend_name = "ReplaySource"
        self.first_frame: Optional[np.ndarray] = None
        self.last_error: str = ""
        self.frames_read: int = 0
        self.last_frame_status: FrameStatus = FrameStatus.CAMERA_FAULT
        self.last_frame_id: int = 0
        self.last_capture_timestamp: float = 0.0
        self.frames_dropped: int = 0
        self.queue_size: int = 0
        self.camera_fps: float = float(fps)
        self._frames: List[np.ndarray] = []
        self._cursor: int = 0
        self._running: bool = False

    @property
    def is_running(self) -> bool:
        return self._running and self._cursor < len(self._frames)

    def start(self) -> bool:
        self._frames = []
        self._cursor = 0
        self.frames_read = 0
        self.frames_dropped = 0
        self.last_error = ""

        if isinstance(self.source, (str, Path)):
            path = Path(self.source)
            if path.is_dir():
                exts = {".jpg", ".jpeg", ".png", ".bmp"}
                files = sorted(p for p in path.iterdir() if p.suffix.lower() in exts)
                for fp in files:
                    img = cv2.imread(str(fp))
                    if img is not None and img.size > 0:
                        self._frames.append(img)
            elif path.is_file():
                cap = cv2.VideoCapture(str(path))
                if not cap.isOpened():
                    self.last_error = f"Could not open replay video: {path}"
                    return False
                try:
                    vid_fps = cap.get(cv2.CAP_PROP_FPS)
                    if vid_fps and vid_fps > 1.0:
                        self.camera_fps = round(float(vid_fps), 1)
                    while True:
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        self._frames.append(frame)
                finally:
                    cap.release()
            else:
                self.last_error = f"Replay source not found: {path}"
                return False
        else:
            for item in self.source:
                if isinstance(item, np.ndarray) and item.size > 0:
                    self._frames.append(item)

        if not self._frames:
            self.last_error = "No valid frames loaded in replay source."
            return False

        self.first_frame = self._frames[0]
        self._running = True
        self.queue_size = len(self._frames)
        self.last_frame_status = FrameStatus.OK
        return True

    def read_frame(self) -> Optional[np.ndarray]:
        if not self._running or self._cursor >= len(self._frames):
            self.last_frame_status = FrameStatus.READ_FAILED
            return None
        frame = self._frames[self._cursor]
        self._cursor += 1
        self.frames_read += 1
        self.last_frame_id = self.frames_read
        self.last_capture_timestamp = time.time()
        self.queue_size = len(self._frames) - self._cursor
        self.last_frame_status = FrameStatus.OK
        return frame

    def read_pending_frames(self, max_batch: int = 16) -> List[np.ndarray]:
        if not self._running or self._cursor >= len(self._frames):
            return []
        end = min(len(self._frames), self._cursor + max(1, max_batch))
        batch = self._frames[self._cursor:end]
        self._cursor = end
        self.frames_read += len(batch)
        self.last_frame_id = self.frames_read
        self.last_capture_timestamp = time.time()
        self.queue_size = len(self._frames) - self._cursor
        self.last_frame_status = FrameStatus.OK
        return list(batch)

    def release(self) -> None:
        self._running = False


def evaluate_replay_sequence(
    pipeline: Any,
    frames: Sequence[np.ndarray],
    expected_shots: Optional[Sequence[ExpectedShot]] = None,
    already_warped: bool = True,
) -> Dict[str, Any]:
    """
    Replay frames chronologically through `pipeline` and compute accuracy & latency metrics.
    """
    latencies_ms: List[float] = []
    detected_coins_total = 0
    for frame in frames:
        t0 = time.perf_counter()
        res = pipeline.process_board_view(frame) if already_warped else pipeline.process_frame(frame)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        detected_coins_total += len(res.coins)

    recorded = list(getattr(pipeline.game, "shots", []) or [])
    avg_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    sorted_ms = sorted(latencies_ms)
    p95_ms = sorted_ms[int(0.95 * (len(sorted_ms) - 1))] if sorted_ms else 0.0

    report: Dict[str, Any] = {
        "frames_processed": len(frames),
        "shots_detected": len(recorded),
        "avg_latency_ms": round(avg_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "processing_fps": round(1000.0 / avg_ms, 1) if avg_ms > 1e-3 else 0.0,
        "frames_dropped": 0,
        "mean_detected_coins_per_frame": round(detected_coins_total / len(frames), 2) if frames else 0.0,
        "recorded_shots": recorded,
    }

    if expected_shots is not None:
        exp_list = list(expected_shots)
        n = len(exp_list)
        shooter_ok = verdict_ok = score_ok = turn_ok = 0
        tp = fp = fn = 0
        for idx, exp in enumerate(exp_list):
            if idx >= len(recorded):
                fn += len(exp.pocketed_coins)
                continue
            obs = recorded[idx]
            if obs.get("shot_owner") == exp.shooter or obs.get("player") == exp.shooter:
                shooter_ok += 1
            if obs.get("verdict", obs.get("result")) == exp.verdict:
                verdict_ok += 1
            if (
                exp.score_p1_after is None or obs.get("score_player1") == exp.score_p1_after
            ) and (
                exp.score_p2_after is None or obs.get("score_player2") == exp.score_p2_after
            ):
                score_ok += 1
            if exp.next_turn is None or obs.get("active_player_after") == exp.next_turn:
                turn_ok += 1

            obs_coins = sorted(obs.get("pocketed_coins", []))
            exp_coins = sorted(exp.pocketed_coins)
            rem_obs = list(obs_coins)
            for c in exp_coins:
                if c in rem_obs:
                    tp += 1
                    rem_obs.remove(c)
                else:
                    fn += 1
            fp += len(rem_obs)

        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
        report.update({
            "expected_shots": n,
            "shooter_accuracy": round(shooter_ok / n, 3) if n else 1.0,
            "verdict_accuracy": round(verdict_ok / n, 3) if n else 1.0,
            "score_accuracy": round(score_ok / n, 3) if n else 1.0,
            "turn_accuracy": round(turn_ok / n, 3) if n else 1.0,
            "pocket_precision": round(prec, 3),
            "pocket_recall": round(rec, 3),
            "pocket_tp_fp_fn": (tp, fp, fn),
        })
    return report
