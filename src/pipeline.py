from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from src import config
from src.board.board_calibration import BoardCalibration
from src.evidence.evidence_manager import draw_detections, save_evidence
from src.firebase.firestore_manager import FirestoreManager
from src.game_manager import GameRecord, save_game, utc_now_iso
from src.objects.coin_detection import detect_coins
from src.objects.detection_common import Detection, Point
from src.objects.striker_detection import detect_striker, striker_from_manual
from src.rules.rule_engine import RuleContext, RuleEngine, Verdict
from src.shot.shot_detector import ShotDetector, ShotInfo, ShotState
from src.tracking.object_tracker import ObjectTracker, Track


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
        self.rule_engine = RuleEngine()
        self.frame_index = 0
        self._last_striker_center: Optional[Point] = None

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """Process a camera frame."""
        return self.process_board_view(self.calibration.warp(frame))

    def process_board_view(self, board: np.ndarray) -> FrameResult:
        """Process an already top-down board view."""
        self.frame_index += 1
        index = self.frame_index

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

        tracks = self.tracker.update(detections, index)
        shot = self.shot_detector.update(tracks, index)
        annotated = draw_detections(board, detections)

        verdict, evidence_path = None, None
        if shot is not None:
            verdict = self.rule_engine.evaluate(RuleContext(shot, board.shape[1]))
            evidence_path = self._record_shot(board, detections, shot, verdict)

        return FrameResult(index, board, annotated, striker, coins, tracks,
                           self.shot_detector.state.value, shot, verdict, evidence_path)

    def _record_shot(self, board, detections, shot: ShotInfo, verdict: Verdict) -> Optional[Path]:
        evidence_path = None
        shot_entry = {
            **shot.to_dict(),
            "result": verdict.result,
            "rule_id": verdict.primary_rule_id,
            "timestamp": utc_now_iso(),
        }
        self.game.add_shot(shot_entry)

        if verdict.is_foul:
            evidence_path = save_evidence(board, detections, verdict, self.game.game_id,
                                          shot.shot_number, self.games_dir)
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
                    "timestamp": shot_entry["timestamp"],
                })
        save_game(self.game, self.games_dir)
        if self.firestore is not None and self.firestore.is_connected:
            self.firestore.upload_game(self.game)
        return evidence_path

    def _relative(self, path: Path) -> str:
        """Evidence path relative to the games folder (only this reference goes to Firestore)."""
        try:
            return path.relative_to(self.games_dir).as_posix()
        except ValueError:
            return path.name
