from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src import config
from src.board.board_calibration import (
    BaselineDiagnostic,
    BoardCalibration,
    evaluate_striker_baseline,
    get_striker_baseline_side,
)
from src.board.board_validator import validate_board_view
from src.board.auto_calibration import (
    CALIBRATION_STATUS_LOST,
    CALIBRATION_STATUS_OK,
    CALIBRATION_STATUS_RECALIBRATING,
    CALIBRATION_STATUS_REFINING,
    ContinuousCalibrationManager,
)
from src.evidence.evidence_manager import draw_detections, save_evidence
from src.firebase.firestore_manager import FirestoreManager
from src.frame_debug_log import FrameDebugLogger, collect_pocket_candidates
from src.game_manager import GameRecord, save_game, utc_now_iso
from src.objects.coin_detection import detect_coins
from src.objects.detection_common import Detection, Point
from src.objects.striker_detection import detect_striker, striker_from_manual
from src.rules.rule_engine import RuleContext, RuleEngine, Verdict
from src.shot.shot_detector import ShotDetector, ShotInfo, ShotState
from src.shot_trace import ShotTraceCollector
from src.tracking.object_tracker import ObjectTracker, Track
from src.turn_manager import TurnManager


class LiveUmpireState(str, Enum):
    BOARD_NOT_DETECTED = "BOARD_NOT_DETECTED"
    BOARD_NOT_CALIBRATED = "BOARD_NOT_CALIBRATED"
    BASELINE_UNKNOWN = "BASELINE_UNKNOWN"
    STRIKER_NOT_DETECTED = "STRIKER_NOT_DETECTED"
    WAITING_FOR_SHOT = "WAITING_FOR_SHOT"
    SHOT_IN_PROGRESS = "SHOT_IN_PROGRESS"
    SHOT_COMPLETED = "SHOT_COMPLETED"
    FOUL_CONFIRMED = "FOUL_CONFIRMED"


@dataclass
class FrameResult:
    """Complete result of processing one frame."""

    frame_index: int
    board_view: np.ndarray
    annotated: np.ndarray
    striker: Optional[Detection]
    coins: List[Detection] = field(default_factory=list)
    tracks: List[Track] = field(default_factory=list)
    state: str = ShotState.READY.value
    shot: Optional[ShotInfo] = None
    verdict: Optional[Verdict] = None
    evidence_path: Optional[Path] = None
    striker_baseline_side: str = "unknown"   # live baseline side of the striker in the current frame
    board_valid: bool = True
    board_validation_message: str = ""
    live_state: LiveUmpireState = LiveUmpireState.WAITING_FOR_SHOT
    live_message: str = ""
    baseline_diagnostic: Optional[BaselineDiagnostic] = None
    frame_timestamp: str = ""
    processing_ms: float = 0.0
    locked_shot_owner: Optional[str] = None
    ui_state: str = "NO_SHOT"  # NO_SHOT, IN_PROGRESS, VALID, FOUL, UNKNOWN
    calibration_state: str = CALIBRATION_STATUS_OK

    @property
    def striker_detected(self) -> bool:
        return self.striker is not None

    @property
    def striker_coordinates(self) -> Optional[Tuple[float, float]]:
        return self.striker.center if self.striker else None

    @property
    def striker_confidence(self) -> float:
        return float(self.striker.confidence) if self.striker else 0.0

    @property
    def baseline_classification(self) -> str:
        if self.striker is None:
            return "unknown"
        if self.baseline_diagnostic is not None:
            return self.baseline_diagnostic.classification
        return self.striker_baseline_side

    @property
    def baseline_confidence(self) -> float:
        if self.striker is None:
            return 0.0
        if self.baseline_diagnostic is not None:
            return float(self.baseline_diagnostic.confidence)
        return 0.0


class FairStrikePipeline:
    """The full flow from detection to result."""

    def __init__(
        self,
        calibration: BoardCalibration,
        game: GameRecord,
        games_dir: Optional[Path] = None,
        firestore: Optional[FirestoreManager] = None,
        manual_striker: Optional[Detection] = None,
        queen_color_reference: Optional[tuple] = None,
        striker_color_reference: Optional[tuple] = None,
        black_color_reference: Optional[tuple] = None,
        white_color_reference: Optional[tuple] = None,
        turn_manager: Optional[TurnManager] = None,
        debug_log_path: Optional[Path] = None,
        enable_continuous_calibration: bool = True,
    ) -> None:
        self.calibration = calibration
        self.game = game
        self.games_dir = games_dir or config.GAMES_DIR
        self.firestore = firestore
        self.manual_striker = manual_striker  # fallback only: used when automatic detection fails
        self.queen_color_reference = queen_color_reference
        self.striker_color_reference = striker_color_reference
        self.black_color_reference = black_color_reference
        self.white_color_reference = white_color_reference
        self.tracker = ObjectTracker()
        self.shot_detector = ShotDetector()
        existing_shot_count = max([s.get("shot_number", 0) for s in getattr(self.game, "shots", [])], default=0)
        if existing_shot_count == 0 and getattr(self.game, "shots", None):
            existing_shot_count = len(self.game.shots)
        self.shot_detector.shot_count = existing_shot_count

        self.rule_engine = RuleEngine()
        self.frame_index = 0
        self._last_striker_center: Optional[Point] = None
        self.event_log: List[Dict[str, Any]] = []
        self._last_shooter_name: str = ""   # name of the player who took the last completed shot
        self._pre_shot_board: Optional[np.ndarray] = None
        self._pre_shot_detections: List[Detection] = []
        self._shot_start_board: Optional[np.ndarray] = None
        self._shot_start_detections: List[Detection] = []
        self._shot_start_coins_snapshot: List[Dict[str, Any]] = []
        self._locked_shot_owner: Optional[str] = None
        self._recorded_shot_numbers: set = {
            int(s["shot_number"]) for s in getattr(self.game, "shots", []) if s.get("shot_number")
        }
        self._frame_times_ms: List[float] = []
        self._shot_eval_latencies_ms: List[float] = []
        self._last_process_ms: float = 0.0
        self.last_completed_shot_result: Optional[FrameResult] = None
        self.tracer = ShotTraceCollector(self.games_dir, self.game.game_id)
        self.last_trace_path: Optional[Path] = None
        self.debug_log_path: Path = (
            Path(debug_log_path)
            if debug_log_path is not None
            else Path(self.games_dir) / self.game.game_id / "frame_debug.jsonl"
        )
        self.debug_logger = FrameDebugLogger(self.debug_log_path)
        self.calibration_status: str = (
            CALIBRATION_STATUS_OK if self.calibration is not None else "BOARD_NOT_CALIBRATED"
        )
        self.continuous_calib: Optional[ContinuousCalibrationManager] = (
            ContinuousCalibrationManager(self.calibration)
            if (self.calibration is not None and enable_continuous_calibration)
            else None
        )

        if turn_manager is not None:
            self.turn_manager = turn_manager
            self.turn_manager.shot_number = max(self.turn_manager.shot_number, existing_shot_count)
        else:
            self.turn_manager = TurnManager.from_game(
                game,
                require_queen_cover=getattr(game, "require_queen_cover", True),
            )
            self.turn_manager.shot_number = max(self.turn_manager.shot_number, existing_shot_count)

    def log_event(self, event_type: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        self.event_log.append({
            "timestamp": utc_now_iso(),
            "frame_index": self.frame_index,
            "event_type": event_type,
            "message": message,
            "details": details or {},
        })

    def latency_metrics(self) -> Dict[str, Any]:
        avg_ms = sum(self._frame_times_ms) / len(self._frame_times_ms) if self._frame_times_ms else 0.0
        proc_fps = round(1000.0 / avg_ms, 1) if avg_ms > 1e-3 else 0.0
        avg_shot_ms = (
            sum(self._shot_eval_latencies_ms) / len(self._shot_eval_latencies_ms)
            if self._shot_eval_latencies_ms
            else 0.0
        )
        return {
            "last_process_ms": round(self._last_process_ms, 2),
            "avg_process_ms": round(avg_ms, 2),
            "processing_fps": proc_fps,
            "avg_shot_eval_latency_ms": round(avg_shot_ms, 2),
        }

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """Process a camera frame."""
        if frame is None or frame.size == 0:
            self.frame_index += 1
            dummy = np.zeros((600, 600, 3), dtype=np.uint8)
            return FrameResult(
                self.frame_index, dummy, dummy, None, [], [],
                self.shot_detector.state.value, None, None, None,
                striker_baseline_side="unknown",
                board_valid=False,
                board_validation_message="Empty camera frame.",
                live_state=LiveUmpireState.BOARD_NOT_DETECTED,
                live_message="Board not detected – waiting for board.",
            )
        if self.calibration is None:
            self.frame_index += 1
            self.calibration_status = "BOARD_NOT_CALIBRATED"
            dummy = np.zeros((600, 600, 3), dtype=np.uint8)
            self.debug_logger.write_frame(
                frame_number=self.frame_index,
                board_valid=False,
                fsm_state=self.shot_detector.state.value,
                striker=None,
                coins=[],
                tracks=[],
                pocket_candidates=[],
                verdict=None,
                score_p1=self.game.score_player1,
                score_p2=self.game.score_player2,
                active_turn=self.turn_manager.current_turn,
                shot_owner=None,
                shot_number=None,
                ui_state="UNKNOWN" if self.game.shots else "NO_SHOT",
                calibration_state="BOARD_NOT_CALIBRATED",
            )
            return FrameResult(
                self.frame_index, dummy, dummy, None, [], [],
                self.shot_detector.state.value, None, None, None,
                striker_baseline_side="unknown",
                board_valid=False,
                board_validation_message="Calibration missing.",
                live_state=LiveUmpireState.BOARD_NOT_CALIBRATED,
                live_message="Baseline unavailable – calibration required.",
                calibration_state="BOARD_NOT_CALIBRATED",
            )

        cc_status = CALIBRATION_STATUS_OK
        if self.continuous_calib is not None:
            prev_max_speed = max(
                (float(getattr(t, "speed", 0.0)) for t in self.tracker.tracks if getattr(t, "visible", False)),
                default=0.0,
            )
            cc = self.continuous_calib.step(
                frame,
                fsm_state=self.shot_detector.state.value,
                max_speed=prev_max_speed,
            )
            self.calibration = cc.calibration
            self.calibration_status = cc.status
            cc_status = cc.status
            if cc.freeze_verdicts:
                self.frame_index += 1
                idx = self.frame_index
                self._last_striker_center = None
                self._locked_shot_owner = None
                self.last_completed_shot_result = None
                self.shot_detector.reset()
                self.tracker.reset()
                warped = self.calibration.warp(frame)
                annotated = warped.copy() if warped is not None and warped.size > 0 else np.zeros((600, 600, 3), dtype=np.uint8)
                import cv2
                cv2.putText(annotated, cc.status.upper(), (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2)
                cv2.putText(annotated, cc.message[:64], (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
                paused_ui = "UNKNOWN" if self.game.shots else "NO_SHOT"
                self.debug_logger.write_frame(
                    frame_number=idx,
                    board_valid=False,
                    fsm_state=ShotState.READY.value,
                    striker=None,
                    coins=[],
                    tracks=[],
                    pocket_candidates=[],
                    verdict=None,
                    score_p1=self.game.score_player1,
                    score_p2=self.game.score_player2,
                    active_turn=self.turn_manager.current_turn,
                    shot_owner=None,
                    shot_number=None,
                    ui_state=paused_ui,
                    calibration_state=cc.status,
                )
                return FrameResult(
                    idx, warped, annotated, None, [], [],
                    ShotState.READY.value, None, None, None,
                    striker_baseline_side="unknown",
                    board_valid=False,
                    board_validation_message=cc.message,
                    live_state=LiveUmpireState.BOARD_NOT_DETECTED,
                    live_message=cc.message,
                    ui_state=paused_ui,
                    calibration_state=cc.status,
                )

        return self.process_board_view(self.calibration.warp(frame), calibration_state_override=cc_status)

    def process_board_view(
        self,
        board: np.ndarray,
        calibration_state_override: Optional[str] = None,
    ) -> FrameResult:
        """Process an already top-down board view."""
        t_start = time.perf_counter()
        self.frame_index += 1
        index = self.frame_index

        # --- Continuous Board Validation Gate ---
        val = validate_board_view(board)
        if not val.valid:
            if self.tracer.has_active_attempt:
                bad_snap = self.tracer.build_frame_snapshot(
                    frame_id=index,
                    board_visible=False,
                    striker=None,
                    coins=[],
                    tracks=[],
                    shot_detector_state=ShotState.READY.value,
                )
                self.tracer.append_frame(bad_snap)
                cur_turn = self.turn_manager.current_turn
                cur_color = (
                    self.turn_manager.player1_color if cur_turn == "player1" else self.turn_manager.player2_color
                )
                self.last_trace_path = self.tracer.finalize_attempt(
                    shot_number=None,
                    status="aborted_invalid_board",
                    after_board=board,
                    rule_inputs={"board_valid": False, "validation_message": val.message},
                    rule_outputs={"result": "ABORTED", "reason": val.message},
                    score_after={"player1": self.game.score_player1, "player2": self.game.score_player2},
                    active_player_end={
                        "turn": cur_turn,
                        "name": self.turn_manager.current_player_name,
                        "color": cur_color,
                    },
                )
            self._last_striker_center = None
            self._locked_shot_owner = None
            self.last_completed_shot_result = None
            # Gating: when board view is invalid, reset tracker and shot detector
            # so no spurious movement, ghost tracks, or timeout fouls are generated.
            self.shot_detector.reset()
            self.tracker.reset()
            annotated = board.copy() if board is not None and board.size > 0 else np.zeros((600, 600, 3), dtype=np.uint8)
            import cv2
            cv2.putText(annotated, "INVALID BOARD VIEW", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(annotated, val.message[:60], (15, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            invalid_ui = "UNKNOWN" if self.game.shots else "NO_SHOT"
            self.debug_logger.write_frame(
                frame_number=index,
                board_valid=False,
                fsm_state=ShotState.READY.value,
                striker=None,
                coins=[],
                tracks=[],
                pocket_candidates=[],
                verdict=None,
                score_p1=self.game.score_player1,
                score_p2=self.game.score_player2,
                active_turn=self.turn_manager.current_turn,
                shot_owner=None,
                shot_number=None,
                ui_state=invalid_ui,
                calibration_state=CALIBRATION_STATUS_LOST,
            )
            return FrameResult(
                index, board, annotated, None, [], [],
                ShotState.READY.value, None, None, None,
                striker_baseline_side="unknown",
                board_valid=False,
                board_validation_message=val.message,
                live_state=LiveUmpireState.BOARD_NOT_DETECTED,
                live_message=f"Board not detected – waiting for board ({val.message}).",
                ui_state="UNKNOWN" if self.game.shots else "NO_SHOT",
                calibration_state=CALIBRATION_STATUS_LOST,
            )

        striker_result = detect_striker(
            board, previous_center=self._last_striker_center, color_reference=self.striker_color_reference
        )
        striker = striker_result.best
        if striker is None and self.manual_striker is not None:
            striker = striker_from_manual(self.manual_striker.center, self.manual_striker.radius)
        self._last_striker_center = striker.center if striker else None

        coins = detect_coins(
            board, exclude=[striker] if striker else [], queen_color_reference=self.queen_color_reference,
            black_color_reference=self.black_color_reference, white_color_reference=self.white_color_reference,
        ).coins
        detections = ([striker] if striker else []) + coins

        prev_fsm_state = self.shot_detector.state
        tracks = self.tracker.update(detections, index)
        shot = self.shot_detector.update(tracks, index)
        trace_snap = self.tracer.build_frame_snapshot(
            frame_id=index,
            board_visible=True,
            striker=striker,
            coins=coins,
            tracks=tracks,
            shot_detector_state=self.shot_detector.state.value,
        )
        if prev_fsm_state == ShotState.READY and self.shot_detector.state != ShotState.READY:
            self._shot_start_board = (
                self._pre_shot_board.copy() if self._pre_shot_board is not None else board.copy()
            )
            self._shot_start_detections = (
                list(self._pre_shot_detections) if self._pre_shot_detections else list(detections)
            )
            self._shot_start_coins_snapshot = [
                {
                    "track_id": t.track_id,
                    "kind": t.kind,
                    "pos": [round(float(t.position[0]), 1), round(float(t.position[1]), 1)],
                }
                for t in tracks
                if t.group == "coin" and t.visible
            ]
            # TurnManager is the single source of truth for shot ownership (Req 5).
            # A striker placed on the opponent's baseline does NOT silently switch turn.
            locked_side = self.shot_detector._shot_baseline_side
            settled_n = getattr(self.shot_detector, "_ready_settled_count", 0)
            self._locked_shot_owner = self.turn_manager.current_turn
            owner_name = (
                self.turn_manager.player1_name
                if self._locked_shot_owner == "player1"
                else self.turn_manager.player2_name
            )
            self.tracer.start_attempt(
                attempt_hint=self.shot_detector.shot_count + 1,
                start_snap=trace_snap,
                before_board=self._shot_start_board,
                score_before={
                    "player1": self.turn_manager.score_player1,
                    "player2": self.turn_manager.score_player2,
                },
                active_player_start={
                    "turn": self.turn_manager.current_turn,
                    "name": self.turn_manager.current_player_name,
                    "color": (
                        self.turn_manager.player1_color
                        if self.turn_manager.current_turn == "player1"
                        else self.turn_manager.player2_color
                    ),
                    "locked_shot_owner": self._locked_shot_owner,
                },
            )
            self.log_event(
                event_type="SHOT_STARTED",
                message=f"Shot started by {owner_name} ({self._locked_shot_owner}); owner locked.",
                details={
                    "frame_index": index,
                    "shot_owner": self._locked_shot_owner,
                    "baseline_side": locked_side,
                    "settled_frames": settled_n,
                },
            )
        elif self.shot_detector.state == ShotState.READY and shot is None:
            if self.tracer.has_active_attempt:
                self.tracer.append_frame(trace_snap)
                cur_turn = self.turn_manager.current_turn
                cur_color = (
                    self.turn_manager.player1_color if cur_turn == "player1" else self.turn_manager.player2_color
                )
                self.last_trace_path = self.tracer.finalize_attempt(
                    shot_number=None,
                    status="aborted_cancelled",
                    after_board=board,
                    rule_inputs={"shot_info": None},
                    rule_outputs={"result": "CANCELLED"},
                    score_after={"player1": self.game.score_player1, "player2": self.game.score_player2},
                    active_player_end={
                        "turn": cur_turn,
                        "name": self.turn_manager.current_player_name,
                        "color": cur_color,
                    },
                )
            self._locked_shot_owner = None
            self._pre_shot_board = board.copy()
            self._pre_shot_detections = list(detections)
            self.tracer.record_ready_frame(trace_snap, board)
        elif self.tracer.has_active_attempt:
            self.tracer.append_frame(trace_snap)
        elif shot is not None:
            self.tracer.start_attempt(
                attempt_hint=shot.shot_number,
                start_snap=trace_snap,
                before_board=self._shot_start_board or board,
                score_before={
                    "player1": self.turn_manager.score_player1,
                    "player2": self.turn_manager.score_player2,
                },
                active_player_start={
                    "turn": self.turn_manager.current_turn,
                    "name": self.turn_manager.current_player_name,
                    "color": (
                        self.turn_manager.player1_color
                        if self.turn_manager.current_turn == "player1"
                        else self.turn_manager.player2_color
                    ),
                    "locked_shot_owner": self._locked_shot_owner,
                },
            )
        annotated = draw_detections(board, detections)

        verdict, evidence_path = None, None
        if shot is not None:
            t_eval_start = time.perf_counter()
            raw_verdict = self.rule_engine.evaluate(
                RuleContext(
                    shot,
                    board.shape[1],
                    queen_pending_cover=(self.turn_manager.queen_status == "pending_cover"),
                    queen_claimer=self.turn_manager.queen_claimer,
                    active_player=self.turn_manager.current_turn,
                )
            )
            verdict, evidence_path = self._record_shot(board, detections, shot, raw_verdict)
            end_turn = self.turn_manager.current_turn
            end_color = (
                self.turn_manager.player1_color if end_turn == "player1" else self.turn_manager.player2_color
            )
            self.last_trace_path = self.tracer.finalize_attempt(
                shot_number=shot.shot_number,
                status="completed",
                after_board=board,
                rule_inputs={
                    "board_size": int(board.shape[1]),
                    "locked_shot_owner": self._locked_shot_owner,
                    "shot": shot.to_dict(),
                },
                rule_outputs={
                    "raw_result": raw_verdict.result,
                    "raw_primary_rule_id": raw_verdict.primary_rule_id,
                    "raw_outcomes": [
                        {"rule_id": o.rule_id, "name": o.name, "status": o.status, "message": o.message, "evidence": o.evidence}
                        for o in raw_verdict.outcomes
                    ],
                    "final_result": verdict.result,
                    "final_primary_rule_id": verdict.primary_rule_id,
                    "final_reason": getattr(verdict, "reason", ""),
                    "final_confidence": float(getattr(verdict, "confidence", 0.0)),
                    "final_outcomes": [
                        {"rule_id": o.rule_id, "name": o.name, "status": o.status, "message": o.message, "evidence": o.evidence}
                        for o in verdict.outcomes
                    ],
                    "evidence_path": self._relative(evidence_path) if evidence_path else "",
                },
                score_after={
                    "player1": self.game.score_player1,
                    "player2": self.game.score_player2,
                },
                active_player_end={
                    "turn": end_turn,
                    "name": self.turn_manager.current_player_name,
                    "color": end_color,
                },
            )
            eval_ms = (time.perf_counter() - t_eval_start) * 1000.0
            self._shot_eval_latencies_ms.append(eval_ms)
            if len(self._shot_eval_latencies_ms) > 50:
                self._shot_eval_latencies_ms = self._shot_eval_latencies_ms[-50:]
            self._locked_shot_owner = None

        # Geometric baseline evaluation & diagnostics (read-only; TurnManager remains authoritative)
        diag = evaluate_striker_baseline(
            striker.center if striker else None,
            board.shape[1],
            striker.confidence if striker else 0.0,
        )

        # Live baseline side of the striker in THIS frame:
        # 1. If a shot is in progress, use the locked shot baseline side (authoritative shot owner)
        # 2. If striker is detected in this frame, use diag.classification (authoritative geometric truth)
        # 3. If a shot just finished in this frame, use shot.baseline_side for the completed shot
        # 4. If striker is absent, baseline classification for this frame is strictly "unknown".
        if self.shot_detector.state in (ShotState.STRIKER_MOVING, ShotState.OBJECTS_MOVING) and (
            self._locked_shot_owner in ("player1", "player2") or self.shot_detector._shot_baseline_side != "unknown"
        ):
            live_side = (
                self._locked_shot_owner
                if self._locked_shot_owner in ("player1", "player2")
                else self.shot_detector._shot_baseline_side
            )
        elif striker is not None:
            live_side = diag.classification
        elif shot is not None and shot.baseline_side != "unknown":
            live_side = shot.baseline_side
        else:
            live_side = "unknown"

        # Determine 8-state live umpire state & message
        if shot is not None and verdict is not None:
            shooter_display = self._last_shooter_name or "Unknown Player"
            if verdict.is_foul:
                live_state = LiveUmpireState.FOUL_CONFIRMED
                foul_msg = verdict.violations[0].message if verdict.violations else "Rule violation"
                live_message = f"Foul Confirmed ({verdict.primary_rule_id or 'Foul'}): {foul_msg} — {shooter_display}"
            else:
                live_state = LiveUmpireState.SHOT_COMPLETED
                if verdict.is_needs_review:
                    review_msg = verdict.needs_review_items[0].message if verdict.needs_review_items else "Review required"
                    live_message = f"Shot Completed (Needs Review): {review_msg}"
                else:
                    live_message = f"Shot Completed: Valid shot by {shooter_display}. Next: {self.turn_manager.current_player_name}."
        elif self.shot_detector.state in (ShotState.STRIKER_MOVING, ShotState.OBJECTS_MOVING):
            live_state = LiveUmpireState.SHOT_IN_PROGRESS
            locked_key = self._locked_shot_owner or self.turn_manager.current_turn
            locked_name = (
                self.turn_manager.player1_name
                if locked_key == "player1"
                else self.turn_manager.player2_name
            )
            live_message = f"Shot in progress by {locked_name} ({locked_key}) – tracking pieces in motion."
        elif striker is None:
            live_state = LiveUmpireState.STRIKER_NOT_DETECTED
            live_message = "Striker not detected on board."
        elif live_side == "unknown":
            live_state = LiveUmpireState.BASELINE_UNKNOWN
            live_message = f"Striker outside valid baselines: {diag.message}"
        else:
            live_state = LiveUmpireState.WAITING_FOR_SHOT
            live_message = f"Striker ready on {live_side} baseline ({int(diag.confidence * 100)}% conf) – waiting for shot."

        proc_ms = (time.perf_counter() - t_start) * 1000.0
        self._last_process_ms = proc_ms
        self._frame_times_ms.append(proc_ms)
        if len(self._frame_times_ms) > 60:
            self._frame_times_ms = self._frame_times_ms[-60:]

        if shot is not None and verdict is not None:
            if verdict.is_foul:
                ui_state = "FOUL"
            elif verdict.is_unknown:
                ui_state = "UNKNOWN"
            else:
                ui_state = "VALID"
        elif self.shot_detector.state in (ShotState.STRIKER_MOVING, ShotState.OBJECTS_MOVING):
            self.last_completed_shot_result = None
            ui_state = "IN_PROGRESS"
        elif self.last_completed_shot_result is not None and self.last_completed_shot_result.verdict is not None:
            last_v = self.last_completed_shot_result.verdict
            ui_state = "FOUL" if last_v.is_foul else ("UNKNOWN" if last_v.is_unknown else "VALID")
        elif self.game.shots:
            last_raw = str(self.game.shots[-1].get("verdict") or self.game.shots[-1].get("result") or "UNKNOWN")
            ui_state = "UNKNOWN" if last_raw in ("UNKNOWN", "NEEDS_REVIEW") else (
                "FOUL" if last_raw == "FOUL" else "VALID"
            )
        else:
            ui_state = "NO_SHOT"

        frame_res = FrameResult(
            index, board, annotated, striker, coins, tracks,
            self.shot_detector.state.value, shot, verdict, evidence_path,
            striker_baseline_side=live_side,
            board_valid=True,
            board_validation_message="Board valid.",
            live_state=live_state,
            live_message=live_message,
            baseline_diagnostic=diag,
            frame_timestamp=utc_now_iso(),
            processing_ms=round(proc_ms, 2),
            locked_shot_owner=self._locked_shot_owner,
            ui_state=ui_state,
            calibration_state=calibration_state_override or CALIBRATION_STATUS_OK,
        )
        if shot is not None and verdict is not None:
            self.last_completed_shot_result = frame_res
        completed_shot_owner = (
            self.game.shots[-1].get("shot_owner")
            if (shot is not None and self.game.shots)
            else self._locked_shot_owner
        )
        p_candidates = collect_pocket_candidates(tracks, board.shape[1], shot)
        self.calibration_status = frame_res.calibration_state
        self.debug_logger.write_frame(
            frame_number=index,
            board_valid=True,
            fsm_state=self.shot_detector.state.value,
            striker=striker,
            coins=coins,
            tracks=tracks,
            pocket_candidates=p_candidates,
            verdict=verdict.result if verdict is not None else None,
            score_p1=self.game.score_player1,
            score_p2=self.game.score_player2,
            active_turn=self.turn_manager.current_turn,
            shot_owner=completed_shot_owner,
            shot_number=shot.shot_number if shot is not None else None,
            ui_state=ui_state,
            calibration_state=frame_res.calibration_state,
        )
        if shot is not None:
            last_delta = int(self.game.shots[-1].get("score_delta", 0)) if self.game.shots else 0
            self.debug_logger.write_shot(
                frame_number=index,
                shot=shot,
                fsm_state=self.shot_detector.state.value,
                striker=striker,
                pocket_candidates=p_candidates,
                verdict=verdict.result if verdict is not None else None,
                shot_owner=completed_shot_owner,
                active_turn=self.turn_manager.current_turn,
                score_p1=self.game.score_player1,
                score_p2=self.game.score_player2,
                score_delta=last_delta,
                calibration_state=frame_res.calibration_state,
            )
        return frame_res

    def _record_shot(self, board, detections, shot: ShotInfo, verdict: Verdict) -> Tuple[Verdict, Optional[Path]]:
        # Idempotency guard: prevent duplicate scoring if a shot number is submitted twice.
        if shot.shot_number in self._recorded_shot_numbers:
            return verdict, None
        self._recorded_shot_numbers.add(int(shot.shot_number))
        evidence_path = None

        # --- CRITICAL: Never declare FOUL or VALID on insufficient visual evidence ---
        if verdict.is_foul and (shot.striker_start is None or shot.baseline_side == "unknown"):
            from src.rules.rule_engine import RuleOutcome, STATUS_NEEDS_REVIEW, RESULT_NEEDS_REVIEW
            unverified_outcome = RuleOutcome(
                rule_id=verdict.primary_rule_id or "R_UNVERIFIED",
                name="Unverified Striker",
                status=STATUS_NEEDS_REVIEW,
                message="Striker baseline could not be verified at shot start. Umpire review required.",
                limitation="Striker position or baseline was not clearly observed at shot start.",
                evidence={"baseline_side": shot.baseline_side, "striker_start": shot.striker_start},
            )
            verdict = Verdict(
                RESULT_NEEDS_REVIEW,
                [unverified_outcome] + [o for o in verdict.outcomes if o.status != "FOUL"],
                confidence=0.45,
                reason=unverified_outcome.message,
            )
        elif verdict.result == "VALID":
            # Do not rubber-stamp VALID when frames were dropped or hand occlusion obscures coin loss
            anoms = set(getattr(shot, "anomalies", []) or [])
            if "frame_drop" in anoms or (
                "hand_occlusion" in anoms and shot.lost_coin_ids and not shot.pocketed_coins
            ):
                from src.rules.rule_engine import RuleOutcome, STATUS_NEEDS_REVIEW, RESULT_NEEDS_REVIEW
                uncertain_outcome = RuleOutcome(
                    rule_id="R_EVIDENCE",
                    name="Insufficient Visual Evidence",
                    status=STATUS_NEEDS_REVIEW,
                    message="Visual evidence is incomplete (frame drop or occlusion during shot); requires review.",
                    limitation="Important frames were dropped or obscured during object motion.",
                    evidence={"anomalies": sorted(anoms), "lost_coin_ids": shot.lost_coin_ids},
                )
                verdict = Verdict(
                    RESULT_NEEDS_REVIEW,
                    [uncertain_outcome] + list(verdict.outcomes),
                    confidence=0.4,
                    reason=uncertain_outcome.message,
                )

        # --- TURN MANAGER IS SINGLE SOURCE OF TRUTH (Req 5) ---
        # Never override active player from striker baseline mid-shot or across turns.
        prev_turn = self.turn_manager.current_turn
        prev_player_name = self.turn_manager.current_player_name
        prev_player_id = self.turn_manager.current_player_id
        score_before_p1 = self.turn_manager.score_player1
        score_before_p2 = self.turn_manager.score_player2
        self._last_shooter_name = prev_player_name  # store for live message display

        # Determine reason message
        reason_msg = ""
        if verdict.violations:
            reason_msg = verdict.violations[0].message
        elif verdict.needs_review_items:
            reason_msg = verdict.needs_review_items[0].message

        # Record outcome in TurnManager
        turn_rec = self.turn_manager.record_shot_outcome(
            shot_number=shot.shot_number,
            is_foul=verdict.is_foul,
            foul_reason=reason_msg,
            pocketed_coins=shot.pocketed_coins,
            is_needs_review=verdict.is_needs_review,
        )

        new_turn = self.turn_manager.current_turn
        new_player_name = self.turn_manager.current_player_name

        # Synchronize authoritative GameRecord state
        self.game.score_player1 = self.turn_manager.score_player1
        self.game.score_player2 = self.turn_manager.score_player2
        self.game.current_turn = self.turn_manager.current_turn
        self.game.turn_history = [t.to_dict() for t in self.turn_manager.turn_history]
        self.game.queen_status = self.turn_manager.queen_status
        self.game.queen_claimer = self.turn_manager.queen_claimer
        self.game.scoring_policy = getattr(self.turn_manager, "scoring_policy", "custom_prototype")

        if verdict.is_foul or verdict.is_needs_review:
            # For pre-shot placement violations (R002), save the actual shot-start snapshot
            use_start_snapshot = (
                verdict.primary_rule_id == "R002"
                and self._shot_start_board is not None
            )
            ev_board = self._shot_start_board if use_start_snapshot else board
            ev_dets = self._shot_start_detections if use_start_snapshot else detections
            evidence_path = save_evidence(ev_board, ev_dets, verdict, self.game.game_id,
                                          shot.shot_number, self.games_dir)
            if verdict.is_foul:
                for outcome in verdict.violations:
                    self.game.add_foul({
                        "game_id": self.game.game_id,
                        "shot_id": f"shot_{shot.shot_number:03d}",
                        "shot_number": shot.shot_number,
                        "result": verdict.result,
                        "rule_evidence": outcome.evidence,
                        "rule_id": outcome.rule_id,
                        "rule_name": outcome.name,
                        "message": outcome.message,
                        "limitation": outcome.limitation,
                        "evidence_path": self._relative(evidence_path),
                        "timestamp": utc_now_iso(),
                        "player": prev_turn,           # "player1" or "player2"
                        "player_id": prev_player_id,
                        "player_name": prev_player_name,
                        "turn": prev_turn,
                    })

        shot_id = f"shot_{shot.shot_number:03d}"
        foul_info = []
        if verdict.is_foul:
            for outcome in verdict.violations:
                foul_info.append({
                    "rule_id": outcome.rule_id,
                    "rule_name": outcome.name,
                    "message": outcome.message,
                    "evidence": outcome.evidence,
                })
        elif verdict.is_needs_review:
            for outcome in verdict.needs_review_items:
                foul_info.append({
                    "rule_id": outcome.rule_id,
                    "rule_name": outcome.name,
                    "message": outcome.message,
                    "evidence": outcome.evidence,
                })

        fb_status = "local_only"
        if verdict.result == "UNKNOWN":
            proc_status = "unknown_needs_confirmation"
        elif verdict.is_needs_review:
            proc_status = "needs_review"
        else:
            proc_status = "completed"
        pocketed_coin_ids = [d.get("track_id") for d in shot.pocketed_coin_details if "track_id" in d]
        pocketed_coin_colors = [str(c).lower().replace("coin_", "") for c in shot.pocketed_coins]
        shot_entry = {
            **shot.to_dict(),
            "shot_id": shot_id,
            "match_id": self.game.game_id,
            "game_id": self.game.game_id,
            "frame_id": self.frame_index,
            "shooter_id": prev_player_id,
            "player_id": prev_player_id,
            "player_name": prev_player_name,
            "shot_owner": prev_turn,
            "entry_source": "AUTO",
            "manual_override": False,
            "shot_number": shot.shot_number,
            "start_timestamp": shot.start_timestamp or utc_now_iso(),
            "completion_timestamp": shot.completion_timestamp or utc_now_iso(),
            "verdict": verdict.result,
            "result": verdict.result,
            "verdict_reason": getattr(verdict, "reason", "") or reason_msg,
            "evidence_confidence": round(float(getattr(verdict, "confidence", getattr(shot, "evidence_confidence", 1.0))), 2),
            "verdict_details": {
                "shot_id": shot_id,
                "shooter_id": prev_player_id,
                "shot_owner": prev_turn,
                "rule_id": verdict.primary_rule_id or "",
                "evidence_frame": self.frame_index,
                "striker_start": shot.striker_start,
                "striker_end": shot.striker_end,
                "pocket_events": shot.pocketed_coin_details,
                "reason": getattr(verdict, "reason", "") or reason_msg or "Valid shot.",
                "confidence": round(float(getattr(verdict, "confidence", 1.0)), 2),
                "processing_latency_ms": round(self._last_process_ms, 2),
            },
            "processing_status": proc_status,
            "scoring_policy": getattr(self.turn_manager, "scoring_policy", "custom_prototype"),
            "queen_status": self.turn_manager.queen_status,
            "queen_claimer": self.turn_manager.queen_claimer,
            "rule_id": verdict.primary_rule_id or "",
            "foul_reason": reason_msg,
            "foul_information": foul_info,
            "timestamp": utc_now_iso(),
            # Store BOTH the turn key ("player1"/"player2") AND the display name
            # so that statistics lookups by either key work correctly.
            "player": prev_turn,           # "player1" or "player2"
            "turn": prev_turn,
            "active_player_before": prev_turn,
            "active_player_after": new_turn,
            "coin_positions_before": list(self._shot_start_coins_snapshot),
            "pocketed_coins": shot.pocketed_coins,
            "pocketed_coin_ids": pocketed_coin_ids,
            "pocketed_coin_colors": pocketed_coin_colors,
            "pocket_events": shot.pocketed_coin_details,
            "score_delta": turn_rec.score_delta,
            "retained_turn": turn_rec.retained_turn,
            "score_before_player1": score_before_p1,
            "score_before_player2": score_before_p2,
            "score_player1": self.game.score_player1,
            "score_player2": self.game.score_player2,
            "baseline_side": shot.baseline_side,
            "evidence_reference": self._relative(evidence_path) if evidence_path else "",
            "evidence_path": self._relative(evidence_path) if evidence_path else "",
            "firebase_sync_status": fb_status,
        }
        self.game.add_shot(shot_entry)
        self._shot_start_board = None
        self._shot_start_detections = []
        self._shot_start_coins_snapshot = []

        # Purge vanished coin tracks (missed > 0) and clear striker tracks so dead tracks
        # from this shot never resurrect as false detections or pocket events in the next shot.
        self.tracker.purge_missed_tracks()
        self.tracker._tracks = {tid: t for tid, t in self.tracker._tracks.items() if t.group != "striker"}
        self._last_striker_center = None

        # Event logging
        self.log_event(
            event_type="SHOT_DETECTED",
            message=f"Shot #{shot.shot_number} completed by {prev_player_name} ({prev_turn}). Result: {verdict.result}.",
            details={
                "shot_number": shot.shot_number,
                "frame_id": self.frame_index,
                "player": prev_turn,
                "player_name": prev_player_name,
                "baseline_side": shot.baseline_side,
                "striker_start": shot.striker_start,
                "striker_end": shot.striker_end,
                "duration_frames": shot.duration_frames,
                "result": verdict.result,
                "pocketed_coins": shot.pocketed_coins,
                "pocket_events": shot.pocketed_coin_details,
                "score_before": (score_before_p1, score_before_p2),
                "score_after": (self.game.score_player1, self.game.score_player2),
                "next_player": new_turn,
            }
        )
        if verdict.is_foul:
            self.log_event(
                event_type="FOUL_DECLARED",
                message=f"Foul declared on {prev_player_name}: {reason_msg}",
                details={
                    "shot_number": shot.shot_number,
                    "player": prev_turn,
                    "rule_id": verdict.primary_rule_id,
                    "reason": reason_msg,
                    "evidence_path": self._relative(evidence_path) if evidence_path else "",
                }
            )
        if prev_turn != new_turn:
            switch_reason = (
                "foul penalty"
                if verdict.is_foul
                else ("no own coin pocketed" if not shot.pocketed_coins else "opponent coin / cover expired")
            )
            self.log_event(
                event_type="PLAYER_CHANGED",
                message=f"Turn switched from {prev_player_name} to {new_player_name} ({switch_reason}).",
                details={
                    "previous_player": prev_turn,
                    "new_player": new_turn,
                    "reason": switch_reason,
                    "shot_number": shot.shot_number,
                }
            )

        if self.firestore is not None and self.firestore.is_connected:
            ok, fb_msg = self.firestore.upload_game(self.game, sync_top_level=True)
            shot_entry["firebase_sync_status"] = "synced" if ok else f"failed: {fb_msg}"
        save_game(self.game, self.games_dir)
        return verdict, evidence_path

    def apply_manual_referee_confirmation(
        self, decision: str, pocketed_color: Optional[str] = None
    ) -> Tuple[bool, str]:
        """Manually resolve an UNKNOWN shot (or enter a manual referee decision).

        `decision`: 'VALID' (no coin pocketed), 'FOUL', or 'POCKET' (credits `pocketed_color` or active coin).
        All manually confirmed records are explicitly tagged with `entry_source='MANUAL'` and
        `manual_override=True`.
        """
        if self.game.is_completed:
            return False, "Match is already completed."
        action = str(decision or "").strip().upper()
        if action not in ("VALID", "FOUL", "POCKET"):
            return False, f"Unsupported referee decision: {decision}"

        # Replace latest pending UNKNOWN / NEEDS_REVIEW shot in-place so counters never double-count.
        pending_idx = None
        for idx in range(len(self.game.shots) - 1, -1, -1):
            s = self.game.shots[idx]
            if str(s.get("verdict") or s.get("result") or "") in ("UNKNOWN", "NEEDS_REVIEW") and not s.get("manual_override"):
                pending_idx = idx
                break

        if pending_idx is not None:
            shot_num = int(self.game.shots[pending_idx].get("shot_number", pending_idx + 1))
            base_entry = dict(self.game.shots[pending_idx])
            # Undo neutral turn record at end of turn_history if it matches shot_num
            self.turn_manager.turn_history = [
                t for t in self.turn_manager.turn_history if t.shot_number != shot_num
            ]
            # Decrement provisional shot counter on active shooter before re-recording cleanly
            if base_entry.get("player") == "player1" and self.turn_manager.shots_player1 > 0:
                self.turn_manager.shots_player1 -= 1
            elif base_entry.get("player") == "player2" and self.turn_manager.shots_player2 > 0:
                self.turn_manager.shots_player2 -= 1
        else:
            shot_num = max([int(s.get("shot_number", 0)) for s in self.game.shots], default=0) + 1
            self.shot_detector.shot_count = max(self.shot_detector.shot_count, shot_num)
            self._recorded_shot_numbers.add(shot_num)
            base_entry = {
                "shot_number": shot_num,
                "shot_id": f"shot_{shot_num:03d}",
                "status": "complete",
                "start_frame": self.frame_index,
                "end_frame": self.frame_index,
                "striker_start": None,
                "striker_end": None,
                "striker_visible_at_end": False,
                "max_striker_speed": 0.0,
                "moved_coin_ids": [],
                "lost_coin_ids": [],
                "coins_before": 0,
                "coins_after": 0,
                "anomalies": [],
                "baseline_side": self.turn_manager.current_turn,
                "start_timestamp": utc_now_iso(),
                "completion_timestamp": utc_now_iso(),
                "duration_frames": 0,
            }

        prev_turn = self.turn_manager.current_turn
        prev_player_name = self.turn_manager.current_player_name
        prev_player_id = self.turn_manager.current_player_id
        score_before_p1 = self.turn_manager.score_player1
        score_before_p2 = self.turn_manager.score_player2

        active_color = (
            self.turn_manager.player1_color if prev_turn == "player1" else self.turn_manager.player2_color
        )
        pockets: List[str] = []
        is_foul = False
        foul_reason = ""
        if action == "FOUL":
            is_foul = True
            foul_reason = "MANUAL referee confirmation: foul penalty applied."
            verdict_str = "FOUL"
            reason_msg = foul_reason
        elif action == "POCKET":
            chosen = str(pocketed_color or active_color).lower().replace("coin_", "")
            pockets = [chosen]
            verdict_str = "VALID"
            reason_msg = f"MANUAL referee confirmation: {chosen} coin pocketed."
        else:
            verdict_str = "VALID"
            reason_msg = "MANUAL referee confirmation: valid shot (no coin pocketed)."

        turn_rec = self.turn_manager.record_shot_outcome(
            shot_number=shot_num,
            is_foul=is_foul,
            foul_reason=foul_reason,
            pocketed_coins=pockets,
            is_needs_review=False,
            umpire_notes=reason_msg,
        )
        new_turn = self.turn_manager.current_turn

        self.game.score_player1 = self.turn_manager.score_player1
        self.game.score_player2 = self.turn_manager.score_player2
        self.game.current_turn = new_turn
        self.game.turn_history = [t.to_dict() for t in self.turn_manager.turn_history]
        self.game.queen_status = self.turn_manager.queen_status
        self.game.queen_claimer = self.turn_manager.queen_claimer

        shot_id = base_entry.get("shot_id") or f"shot_{shot_num:03d}"
        if is_foul:
            self.game.add_foul({
                "game_id": self.game.game_id,
                "shot_id": shot_id,
                "shot_number": shot_num,
                "result": "FOUL",
                "rule_id": "MANUAL",
                "rule_name": "MANUAL Referee Foul",
                "message": reason_msg,
                "entry_source": "MANUAL",
                "manual_override": True,
                "evidence_path": base_entry.get("evidence_path", ""),
                "timestamp": utc_now_iso(),
                "player": prev_turn,
                "player_id": prev_player_id,
                "player_name": prev_player_name,
                "turn": prev_turn,
            })

        base_entry.update({
            "shot_id": shot_id,
            "match_id": self.game.game_id,
            "game_id": self.game.game_id,
            "shooter_id": prev_player_id,
            "player_id": prev_player_id,
            "player_name": prev_player_name,
            "shot_owner": prev_turn,
            "entry_source": "MANUAL",
            "manual_override": True,
            "verdict": verdict_str,
            "result": verdict_str,
            "verdict_reason": reason_msg,
            "evidence_confidence": 1.0,
            "processing_status": "manual_confirmed",
            "rule_id": "MANUAL" if is_foul else "",
            "foul_reason": foul_reason,
            "player": prev_turn,
            "turn": prev_turn,
            "active_player_before": prev_turn,
            "active_player_after": new_turn,
            "pocketed_coins": pockets,
            "pocketed_coin_colors": pockets,
            "score_delta": turn_rec.score_delta,
            "retained_turn": turn_rec.retained_turn,
            "score_before_player1": score_before_p1,
            "score_before_player2": score_before_p2,
            "score_player1": self.game.score_player1,
            "score_player2": self.game.score_player2,
            "timestamp": utc_now_iso(),
        })
        self.game.add_shot(base_entry)
        self.last_completed_shot_result = None
        self.log_event(
            event_type="MANUAL_REFEREE_DECISION",
            message=f"{reason_msg} (Shot #{shot_num}, Player={prev_player_name}, Delta={turn_rec.score_delta:+d})",
            details={"shot_id": shot_id, "decision": action, "entry_source": "MANUAL"},
        )
        if self.firestore is not None and self.firestore.is_connected:
            ok, fb_msg = self.firestore.upload_game(self.game, sync_top_level=True)
            base_entry["firebase_sync_status"] = "synced" if ok else f"failed: {fb_msg}"
        save_game(self.game, self.games_dir)
        return True, reason_msg

    def _relative(self, path: Path) -> str:
        """Evidence path relative to the games folder (only this reference goes to Firestore)."""
        try:
            return path.relative_to(self.games_dir).as_posix()
        except ValueError:
            return path.name
