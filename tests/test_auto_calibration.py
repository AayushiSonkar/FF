"""
tests/test_auto_calibration.py

Goal 1 tests:
- OpenCV 4.10 ((4,1)) and OpenCV 5.x ((4,)) cv2.fitLine shape compatibility
- Automatic board calibration (20-40 frame median + stability spread check) on real game014 & synthetic frames
- Clean failure + diagnostic reason & debug overlay on non-board / dark / glare / tiny frames
- No shot/verdict produced when calibration is missing
- Live Umpiring AppTest: Start -> auto-calibrate -> Board locked -> umpiring -> Recalibrate
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.board import board_detection as bd
from src.board.auto_calibration import (
    AutoCalibrationConfig,
    BoardHealthMonitor,
    auto_calibrate_from_frames,
    classify_calibration_failure,
)
from src.board.board_calibration import compute_calibration, order_corners
from src.board.board_detection import _fit_line_segment, _normalize_fitline_result, _refine_outer_edges, detect_board
from src.game_manager import create_game
from src.pipeline import FairStrikePipeline, LiveUmpireState
from tests.conftest import make_board

APP_PATH = str(ROOT / "src" / "app" / "streamlit_app.py")
REAL_FRAME_014 = ROOT / "tests" / "data" / "real_board_frame_game014.png"


@pytest.mark.parametrize("shape_kind", ["opencv4_4x1", "opencv5_flat4"])
def test_fitline_handles_both_opencv4_and_opencv5_shapes(monkeypatch, shape_kind):
    pts = np.array([[10.0, 20.0], [100.0, 20.0], [200.0, 20.5]], dtype=np.float32)

    def _fake_fitline(points, distType, param, reps, aeps):
        if shape_kind == "opencv4_4x1":
            return np.array([[1.0], [0.0], [50.0], [20.0]], dtype=np.float32)
        return np.array([1.0, 0.0, 50.0, 20.0], dtype=np.float32)

    monkeypatch.setattr(bd.cv2, "fitLine", _fake_fitline)
    vx, vy, x0, y0 = _normalize_fitline_result(_fake_fitline(pts, 0, 0, 0.01, 0.01))
    assert (vx, vy, x0, y0) == pytest.approx((1.0, 0.0, 50.0, 20.0))

    seg = _fit_line_segment(pts, span=300.0)
    assert seg is not None and seg.shape == (4,)

    # Also run full _refine_outer_edges cleanly on real game014 frame under both shapes
    import cv2
    frame = cv2.imread(str(REAL_FRAME_014))
    assert frame is not None
    det = detect_board(frame)
    assert det.found and det.corners is not None


def test_auto_calibration_succeeds_on_real_game014_frames():
    import cv2
    frame = cv2.imread(str(REAL_FRAME_014))
    assert frame is not None
    frames = [frame] * 24
    cfg = AutoCalibrationConfig(target_frames=20, max_frames=30, preview_pause_sec=0.0)
    res = auto_calibrate_from_frames(frames, cfg)
    assert res.locked is True
    assert res.reason == "Board locked"
    assert res.calibration is not None
    assert res.warped_preview is not None and res.warped_preview.shape == (600, 600, 3)
    assert res.accepted_frames >= 20
    assert res.corner_spread_px <= cfg.max_corner_spread_px


def test_auto_calibration_succeeds_on_synthetic_board_frames():
    import cv2
    # Framed board scene matching digital screen setup
    scene = np.full((480, 640, 3), (40, 120, 40), dtype=np.uint8)
    warped_board = make_board(striker=(300, 520), coins=[("black", (180, 180)), ("white", (420, 420))])
    small_board = cv2.resize(warped_board, (340, 340))
    scene[70:410, 150:490] = small_board

    cfg = AutoCalibrationConfig(target_frames=20, max_frames=30, preview_pause_sec=0.0)
    res = auto_calibrate_from_frames([scene] * 22, cfg)
    assert res.locked is True
    assert res.calibration is not None
    assert res.warped_preview.shape == (600, 600, 3)


def test_auto_calibration_fails_cleanly_on_non_board_frames():
    dark = np.full((480, 640, 3), 10, dtype=np.uint8)
    glare = np.full((480, 640, 3), 250, dtype=np.uint8)
    blank_grey = np.full((480, 640, 3), 110, dtype=np.uint8)

    cfg = AutoCalibrationConfig(target_frames=20, max_frames=22, min_accepted=5, preview_pause_sec=0.0)
    res_dark = auto_calibrate_from_frames([dark] * 20, cfg)
    assert not res_dark.locked and "dark" in res_dark.reason.lower()
    assert res_dark.debug_overlay is not None

    res_glare = auto_calibrate_from_frames([glare] * 20, cfg)
    assert not res_glare.locked and "glare" in res_glare.reason.lower()

    res_blank = auto_calibrate_from_frames([blank_grey] * 20, cfg)
    assert not res_blank.locked and "not found" in res_blank.reason.lower()
    assert res_blank.debug_overlay is not None


def test_no_verdict_or_shot_when_calibration_missing(tmp_path):
    game = create_game(tmp_path, player1_name="Aarushi", player2_name="Aayushi")
    pipe = FairStrikePipeline(None, game, games_dir=tmp_path)  # type: ignore[arg-type]
    frame = make_board(striker=(300, 520), coins=[("black", (200, 200))])
    res = pipe.process_frame(frame)
    assert res.board_valid is False
    assert res.live_state == LiveUmpireState.BOARD_NOT_CALIBRATED
    assert res.shot is None and res.verdict is None
    assert len(game.shots) == 0


def test_health_monitor_triggers_recalibration_only_after_sustained_loss():
    board_ok = make_board(striker=(300, 520), coins=[("black", (200, 200))])
    board_lost = np.full((600, 600, 3), 240, dtype=np.uint8)
    mon = BoardHealthMonitor(check_every_n_frames=2, loss_pause_seconds=2.0)

    assert not mon.observe(board_ok, now_monotonic=1.0).should_recalibrate
    assert not mon.observe(board_ok, now_monotonic=2.0).should_recalibrate

    mon.observe(board_lost, now_monotonic=3.0)       # odd frame skipped while last_valid=True
    h1 = mon.observe(board_lost, now_monotonic=3.2)  # periodic check catches loss
    assert not h1.board_valid and not h1.should_recalibrate

    h2 = mon.observe(board_lost, now_monotonic=5.5)
    assert not h2.board_valid and h2.should_recalibrate


def test_live_page_start_auto_calibrates_and_locks_without_manual_steps(tmp_path, monkeypatch):
    import cv2
    import src.app.streamlit_app as sa
    import src.camera.phone_camera as phone_camera
    import src.player_manager as pm

    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)
    monkeypatch.setattr(pm, "PLAYERS_DIR", tmp_path / "players")
    (tmp_path / "players").mkdir(exist_ok=True)
    monkeypatch.setattr(sa, "AUTO_CALIB_PREVIEW_PAUSE_SEC", 0.0)
    monkeypatch.setattr(sa, "AUTO_CALIB_MAX_ATTEMPTS", 1)

    real_frame = cv2.imread(str(REAL_FRAME_014))
    assert real_frame is not None

    class _FiniteCam:
        def __init__(self):
            self.calls = 0
            self.released = False

        def isOpened(self):
            return not self.released

        def read(self):
            self.calls += 1
            if self.calls <= 35:
                return True, real_frame.copy()
            return False, None

        def set(self, *args):
            return True

        def release(self):
            self.released = True

    monkeypatch.setattr(phone_camera, "default_capture_factory", lambda src, api: _FiniteCam())

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()

    # Select Live Detection without creating game -> blocked nicely
    app.sidebar.radio[0].set_value("Live Detection").run()
    assert not app.exception and app.warning

    # Create match -> Open Live Detection -> Press Start
    app.sidebar.radio[0].set_value("Start Game").run()
    next(b for b in app.button if b.label == "Start a new game").click().run()
    assert app.session_state["game"] is not None

    app.sidebar.radio[0].set_value("Live Detection").run()
    assert app.session_state["calibration"] is None
    # Press Start -> auto-calibrates over 24 frames, locks Board, then stops cleanly when finite cam ends
    start_btn = next(b for b in app.button if b.label == "▶ Start")
    start_btn.click().run()

    assert not app.exception
    assert app.session_state["calibration"] is not None
    assert app.session_state["pipeline"] is not None
    assert (tmp_path / app.session_state["game"].game_id / "board_corners.json").is_file()
    assert any("Board locked" in s.value for s in app.success)
    assert any("Calibration OK" in s.value for s in app.success)

    # Confirm UI text has no manual click calibration flow
    assert "streamlit_image_coordinates" not in Path(APP_PATH).read_text(encoding="utf-8")


def test_continuous_calibration_smooths_settled_drift_skips_shot_and_relocks_large_shift():
    import cv2
    from src.board.auto_calibration import (
        CALIBRATION_STATUS_LOST,
        CALIBRATION_STATUS_OK,
        CALIBRATION_STATUS_RECALIBRATING,
        CALIBRATION_STATUS_REFINING,
        ContinuousCalibrationConfig,
        ContinuousCalibrationManager,
    )
    from src.board.board_calibration import compute_calibration

    real_frame = cv2.imread(str(REAL_FRAME_014))
    assert real_frame is not None
    det = detect_board(real_frame)
    assert det.found and det.corners is not None

    # Create shifted initial calibration (slightly off by 4px so refinement should pull closer smoothly)
    init_corners = det.corners.copy() + np.array([4.0, 3.0], dtype=np.float32)
    init_cal = compute_calibration(init_corners, 600)

    cfg = ContinuousCalibrationConfig(
        refine_every_n_frames=5,
        smoothing_alpha=0.25,
        max_small_shift_px=12.0,
        large_shift_px=20.0,
        large_shift_confirmations=1,
        relock_target_frames=4,
        relock_max_frames=10,
        relock_min_accepted=3,
    )
    mgr = ContinuousCalibrationManager(init_cal, cfg)

    # 1) Never refine during active shot or moving pieces (even at frame 5)
    for idx in range(1, 6):
        res = mgr.step(real_frame, fsm_state="STRIKER_MOVING", max_speed=8.0, now_monotonic=float(idx))
    assert not res.updated_corners
    assert np.allclose(res.calibration.corners, init_cal.corners, atol=1e-4)

    # 2) Never refine when occluded by hand (dark block covering >25% of inner wood)
    occluded_warp = init_cal.warp(real_frame).copy()
    occluded_warp[120:480, 120:480] = 10
    for idx in range(6, 11):
        res_occ = mgr.step(
            real_frame,
            warped_board=occluded_warp if idx == 10 else None,
            fsm_state="READY",
            max_speed=0.0,
            now_monotonic=float(idx),
        )
    assert not res_occ.updated_corners
    assert np.allclose(res_occ.calibration.corners, init_cal.corners, atol=1e-4)

    # 3) Settled frame at multiple of 5 -> Refining with exponential smoothing
    for idx in range(11, 16):
        res_ref = mgr.step(real_frame, fsm_state="READY", max_speed=0.0, now_monotonic=float(idx))
    assert res_ref.status == CALIBRATION_STATUS_REFINING
    assert res_ref.updated_corners
    # Must move ~25% toward det.corners, NOT jump 100%
    old_err = float(np.linalg.norm(init_cal.corners - det.corners))
    new_err = float(np.linalg.norm(res_ref.calibration.corners - det.corners))
    assert 0.1 * old_err < new_err < old_err

    # 4) Large shift -> Re-calibrating (freezes verdicts) -> recovers to Calibration OK
    h, w = real_frame.shape[:2]
    M_shift = np.float32([[1, 0, 55], [0, 1, 45]])
    shifted_frame = cv2.warpAffine(real_frame, M_shift, (w, h), borderValue=(25, 25, 25))
    statuses = []
    for idx in range(16, 30):
        r = mgr.step(shifted_frame, fsm_state="READY", max_speed=0.0, now_monotonic=float(idx))
        statuses.append((r.status, r.freeze_verdicts, r.board_valid))
    assert any(st == CALIBRATION_STATUS_RECALIBRATING and frz for st, frz, _ in statuses)
    assert statuses[-1][0] == CALIBRATION_STATUS_OK and not statuses[-1][1]

    # 5) Board blank/lost for >= loss_pause_seconds -> Lost + freeze_verdicts
    blank = np.full_like(real_frame, 20)
    r_lost = None
    for idx in range(30, 38):
        r_lost = mgr.step(blank, fsm_state="READY", max_speed=0.0, now_monotonic=float(idx))
    assert r_lost is not None
    assert r_lost.status == CALIBRATION_STATUS_LOST
    assert r_lost.freeze_verdicts is True
    assert r_lost.board_valid is False
