"""
UNIT / UI-FLOW TEST (synthetic + one real frame): the calibrated image must be the board only, and the
calibration page must show what is needed to judge it. A real browser click is NOT tested here.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.board.board_calibration import compute_calibration
from src.board.board_selection import load_calibration, save_corners
from src.board.click_calibration import (
    GREEN_WARNING_FRACTION,
    MIN_BOARD_SIDE_PX,
    calibration_report,
    detect_on_calibrated_board,
    green_fraction,
    validate_click_corners,
)
from src.game_manager import create_game
from src.pipeline import FairStrikePipeline
from tests.test_click_calibration import CORNERS, SHAPE, calibration_page, find_button, shown  # noqa: F401

REAL_FRAME = Path(__file__).parent / "data" / "real_board_frame_game014.png"
GREEN = (60, 170, 60)       # BGR, like the green table around the digital board
WOOD = (150, 190, 225)


def marker_frame():
    """640x480 green frame with a wooden board whose 4 corners carry different colours (to check orientation)."""
    frame = np.full(SHAPE, GREEN, np.uint8)
    quad = np.array(CORNERS, np.int32)
    cv2.fillConvexPoly(frame, quad, WOOD)
    for (x, y), colour in zip(CORNERS, ((0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255))):  # TL red, TR blue, BR yellow, BL magenta
        cx, cy = int(x + (320 - x) * 0.08), int(y + (270 - y) * 0.08)
        cv2.circle(frame, (cx, cy), 7, colour, -1)
    return frame


# ------------------------------------------------------------------------------------------- orientation / output
@pytest.mark.parametrize("shift", [0, 1, 2, 3])  # the user may start clicking at any corner
def test_calibrated_board_has_a_consistent_orientation_whatever_corner_was_clicked_first(shift):
    clicks = CORNERS[shift:] + CORNERS[:shift]
    corners = validate_click_corners(clicks, SHAPE)
    board = compute_calibration(corners).warp(marker_frame())
    assert board.shape == (600, 600, 3) and board.std() > 1.0

    def centre_of(colour):
        mask = np.all(np.abs(board.astype(int) - np.array(colour)) < 40, axis=2)
        assert mask.sum() > 20, f"marker {colour} is not visible in the calibrated board"
        ys, xs = np.nonzero(mask)
        return xs.mean(), ys.mean()

    red, blue, yellow, magenta = (centre_of(c) for c in ((0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255)))
    assert red[0] < 300 and red[1] < 300              # TL marker is in the top-left quarter
    assert blue[0] > 300 and blue[1] < 300            # TR marker is in the top-right quarter
    assert yellow[0] > 300 and yellow[1] > 300        # BR marker is in the bottom-right quarter
    assert magenta[0] < 300 and magenta[1] > 300      # BL marker is in the bottom-left quarter


def test_a_selection_on_the_board_contains_almost_no_green_but_a_loose_one_does():
    frame = marker_frame()
    tight = compute_calibration(CORNERS).warp(frame)
    centre = np.mean(CORNERS, axis=0)
    loose_corners = [(centre[0] + 1.45 * (x - centre[0]), centre[1] + 1.45 * (y - centre[1])) for x, y in CORNERS]
    loose = compute_calibration(loose_corners).warp(frame)
    assert green_fraction(tight) < GREEN_WARNING_FRACTION < green_fraction(loose)
    tight_report = calibration_report(compute_calibration(CORNERS).corners, frame, tight)
    loose_report = calibration_report(compute_calibration(loose_corners).corners, frame, loose)
    assert not any("green" in w for w in tight_report.warnings)
    assert any("green background" in w for w in loose_report.warnings)


def test_report_contains_resolution_corners_and_validity():
    frame = marker_frame()
    calibration = compute_calibration(CORNERS)
    report = calibration_report(calibration.corners, frame, calibration.warp(frame))
    assert report.valid and report.board_size == (600, 600) and report.frame_size == (640, 480)
    assert list(report.corners) == ["TL", "TR", "BR", "BL"]
    assert report.corners["TL"] == (267.0, 199.0) and report.corners["BR"] == (397.0, 364.0)


def test_an_empty_calibrated_image_is_reported_as_invalid():
    frame = np.zeros(SHAPE, np.uint8)
    report = calibration_report(compute_calibration(CORNERS).corners, frame, np.zeros((600, 600, 3), np.uint8))
    assert not report.valid and any("empty" in w for w in report.warnings)


def test_a_small_board_in_the_frame_gets_an_enlargement_warning():
    frame = marker_frame()  # the board is about 150 px wide here, like on the real DroidCam frame
    report = calibration_report(compute_calibration(CORNERS).corners, frame, compute_calibration(CORNERS).warp(frame))
    assert report.side_px < MIN_BOARD_SIDE_PX and any("enlargement" in w for w in report.warnings)


@pytest.mark.skipif(not REAL_FRAME.exists(), reason="real frame fixture not available")
def test_real_frame_report_is_board_only_but_warns_about_its_small_size():
    frame = cv2.imread(str(REAL_FRAME))
    calibration = compute_calibration(CORNERS)
    report = calibration_report(calibration.corners, frame, calibration.warp(frame))
    assert report.valid and report.green_fraction < GREEN_WARNING_FRACTION
    assert any("enlargement" in w for w in report.warnings)


# ------------------------------------------------------------------------------------------- saved calibration
def test_saved_calibration_loads_and_gives_the_same_calibrated_image(tmp_path):
    save_corners("game_001", CORNERS, games_dir=tmp_path)
    loaded = load_calibration("game_001", games_dir=tmp_path)
    frame = marker_frame()
    assert loaded is not None
    assert np.array_equal(loaded.warp(frame), compute_calibration(CORNERS).warp(frame))
    assert load_calibration("game_404", games_dir=tmp_path) is None


# ------------------------------------------------------------------------------------------- detection input
def test_the_detectors_receive_the_calibrated_board_and_not_the_raw_frame(monkeypatch, tmp_path):
    import src.pipeline as pipeline_module

    seen = {}

    def spy_striker(board, *args, **kwargs):
        seen["striker"] = board.copy()
        return type("R", (), {"best": None})()

    def spy_coins(board, *args, **kwargs):
        seen["coins"] = board.copy()
        return type("C", (), {"coins": []})()

    monkeypatch.setattr(pipeline_module, "detect_striker", spy_striker)
    monkeypatch.setattr(pipeline_module, "detect_coins", spy_coins)
    calibration = compute_calibration(CORNERS)
    pipeline = FairStrikePipeline(calibration, create_game(tmp_path), games_dir=tmp_path)
    raw = marker_frame()
    pipeline.process_frame(raw)
    expected = calibration.warp(raw)
    assert seen["striker"].shape == (600, 600, 3) and seen["coins"].shape == (600, 600, 3)
    assert np.array_equal(seen["striker"], expected) and np.array_equal(seen["coins"], expected)


def test_the_detection_check_runs_on_the_calibrated_board_only(monkeypatch):
    import src.objects.coin_detection as coin_module
    import src.objects.striker_detection as striker_module

    inputs = []
    real_striker, real_coins = striker_module.detect_striker, coin_module.detect_coins
    monkeypatch.setattr(striker_module, "detect_striker", lambda board, *a, **k: (inputs.append(board.shape), real_striker(board))[1])
    monkeypatch.setattr(coin_module, "detect_coins", lambda board, *a, **k: (inputs.append(board.shape), real_coins(board, *a, **k))[1])
    check = detect_on_calibrated_board(compute_calibration(CORNERS).warp(marker_frame()))
    assert inputs and all(shape == (600, 600, 3) for shape in inputs)
    assert check.annotated.shape == (600, 600, 3)


# ------------------------------------------------------------------------------------------- calibration page
def test_calibration_page_shows_the_three_stages_resolution_corners_and_validity(calibration_page):
    app, fake, folder = calibration_page([shown(c) for c in CORNERS])
    find_button(app, "Apply Calibration").click().run()
    assert not app.exception
    assert any(sub.value == "Calibration check" for sub in app.subheader)
    page_text = " ".join(m.value for m in app.markdown)
    assert "Calibration valid:** yes" in page_text and "600 x 600" in page_text
    assert [row for row in app.table[0].value["Corner"]] == ["TL", "TR", "BR", "BL"]


def test_page_detection_test_button_runs_on_the_calibrated_board(calibration_page, monkeypatch):
    import src.objects.coin_detection as coin_module
    import src.objects.striker_detection as striker_module

    shapes = []
    real_striker, real_coins = striker_module.detect_striker, coin_module.detect_coins
    monkeypatch.setattr(striker_module, "detect_striker", lambda board, *a, **k: (shapes.append(board.shape), real_striker(board))[1])
    monkeypatch.setattr(coin_module, "detect_coins", lambda board, *a, **k: (shapes.append(board.shape), real_coins(board, *a, **k))[1])
    app, fake, folder = calibration_page([shown(c) for c in CORNERS])
    find_button(app, "Apply Calibration").click().run()
    find_button(app, "Test Detection on Calibrated Board").click().run()
    assert not app.exception
    assert shapes and all(shape == (600, 600, 3) for shape in shapes)
    assert any("Striker:" in m.value for m in app.markdown)


def test_page_fresh_frame_check_uses_the_camera_and_the_saved_corners(calibration_page, monkeypatch):
    import src.camera.camera_manager as camera_manager
    import src.camera.phone_camera as phone_camera

    class Device:
        released = False

        def isOpened(self):
            return not self.released

        def read(self):
            return True, marker_frame()

        def set(self, *args):
            return True

        def release(self):
            self.released = True

    created = []

    def factory(source, api):
        created.append(source)
        return Device()

    monkeypatch.setattr(phone_camera, "default_capture_factory", factory)
    monkeypatch.setattr(camera_manager, "SETTLE_SECONDS", 0.0)
    app, fake, folder = calibration_page([shown(c) for c in CORNERS])
    find_button(app, "Apply Calibration").click().run()
    find_button(app, "Capture a Fresh Frame and Test (phone must not move)").click().run()
    assert not app.exception and created, "the camera was not used"
    assert sum("Striker:" in m.value for m in app.markdown) >= 1  # the detection check ran on the fresh, calibrated frame
