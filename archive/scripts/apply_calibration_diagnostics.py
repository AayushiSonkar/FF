"""
apply_calibration_diagnostics.py  -  one-off helper (delete it afterwards).

Makes the calibration RESULT inspectable. It does NOT change object detection, thresholds, the camera, the worker,
Firebase, tracking, shots or rules, and it does not change the click logic or the calibration maths.

NEW on the Calibration page, after "Apply Calibration":
  - the three stages side by side: 1 raw capture -> 2 selected board quadrilateral -> 3 calibrated board
  - calibrated resolution, the 4 corner coordinates, "calibration valid", size of the board in the camera frame
  - warnings: green background inside the calibrated image (corners outside the wooden board), a board that is
    very small in the camera frame (strong enlargement = blurry), black letterbox bars, an empty image
  - button "Test Detection on Calibrated Board": runs the detectors on the CALIBRATED BOARD ONLY (read-only)
  - button "Capture a Fresh Frame and Test": new camera frame + the saved corners (shows if the phone has moved)

CHANGES (checked in memory first; if anything is not found NOTHING is written)
  EDIT src/board/click_calibration.py   appends the diagnostics functions (backup: click_calibration.py.backup6)
  EDIT src/app/streamlit_app.py         page_calibration() shows the new section (backup: streamlit_app.py.backup6)
  NEW  tests/test_calibration_diagnostics.py
At the end it runs: python -m py_compile <files>, the focused tests, and the full test suite.

Run from the project root, .venv active:   python apply_calibration_diagnostics.py
"""

import re
import subprocess
import sys
from pathlib import Path

MODULE = Path("src/board/click_calibration.py")
APP = Path("src/app/streamlit_app.py")
TESTS = Path("tests/test_calibration_diagnostics.py")

DIAGNOSTICS_CODE = r'''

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


def detect_on_calibrated_board(board: np.ndarray) -> DetectionCheck:
    """
    Read-only check: run the striker and coin detectors on the CALIBRATED BOARD IMAGE ONLY.
    No thresholds are changed and nothing is saved.
    """
    from src.evidence.evidence_manager import draw_detections
    from src.objects import coin_detection, striker_detection

    striker = striker_detection.detect_striker(board).best
    coins = coin_detection.detect_coins(board, exclude=[striker] if striker else []).coins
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
'''

PAGE_HELPERS_CODE = r'''def _show_detection_check(board: np.ndarray, title: str) -> None:
    """Run the detectors on the CALIBRATED BOARD ONLY (read-only, nothing is saved, no thresholds change)."""
    from src.board.click_calibration import detect_on_calibrated_board

    check = detect_on_calibrated_board(board)
    st.image(check.annotated, channels="BGR", caption=f"Detection on the calibrated board ({title}, {board.shape[1]} x {board.shape[0]})")
    names = {"coin_black": "black coins", "coin_white": "white coins", "queen": "queens"}
    found = ", ".join(f"{check.counts.get(k, 0)} {label}" for k, label in names.items())
    st.write(f"**Striker:** {'found' if check.striker else 'not found'}  |  **Coins:** {found}")
    for message in check.warnings:
        st.warning(message)
    st.caption("This check only shows what the detectors see on the calibrated board. It does not change any setting.")


def _fresh_frame_check(calibration) -> None:
    """Capture a NEW camera frame and apply the saved calibration to it (tests that the phone has not moved)."""
    manager = build_manager()
    if manager is None:
        return
    with st.spinner("Capturing a fresh frame from the camera..."):
        fresh = manager.capture_once()
    if fresh is None:
        st.error(manager.last_error)
        return
    if fresh.shape != st.session_state.frame.shape:
        st.warning(f"The fresh frame has another size {fresh.shape[1]}x{fresh.shape[0]} than the calibration frame "
                   f"{st.session_state.frame.shape[1]}x{st.session_state.frame.shape[0]}. Calibrate again.")
    left, right = st.columns(2)
    left.image(draw_corners_preview(fresh, calibration.corners), channels="BGR",
               caption="Fresh frame with the SAVED corners (the outline must still match the board)")
    right.image(calibration.warp(fresh), channels="BGR", caption="Fresh frame, calibrated")
    _show_detection_check(calibration.warp(fresh), "fresh camera frame")


def _calibration_diagnostics(frame: np.ndarray, calibration) -> None:
    """Raw frame -> selected quadrilateral -> calibrated board, with the facts needed to judge the calibration."""
    from src.board.click_calibration import calibration_report

    board = calibration.warp(frame)
    report = calibration_report(calibration.corners, frame, board)
    st.subheader("Calibration check")
    raw_col, selected_col, board_col = st.columns(3)
    raw_col.image(frame, channels="BGR", caption=f"1. Raw capture ({report.frame_size[0]} x {report.frame_size[1]})")
    selected_col.image(draw_corners_preview(frame, calibration.corners), channels="BGR",
                       caption="2. Selected board quadrilateral")
    board_col.image(board, channels="BGR", caption=f"3. Calibrated board ({report.board_size[0]} x {report.board_size[1]})")
    st.write(f"**Calibration valid:** {'yes' if report.valid else 'NO'}  |  "
             f"**Calibrated image:** {report.board_size[0]} x {report.board_size[1]} px  |  "
             f"**Board in the camera frame:** about {report.side_px:.0f} px wide ({report.coverage * 100:.1f}% of the frame)  |  "
             f"**Green background in the calibrated image:** {report.green_fraction * 100:.1f}%")
    st.table([{"Corner": name, "x": round(x, 1), "y": round(y, 1)} for name, (x, y) in report.corners.items()])
    for message in report.warnings:
        st.warning(message)
    if report.valid and not report.warnings:
        st.success("The calibrated image looks like the board only. You can test the detection on it below.")
    test_col, fresh_col = st.columns(2)
    run_test = test_col.button("Test Detection on Calibrated Board")
    run_fresh = fresh_col.button("Capture a Fresh Frame and Test (phone must not move)")
    if run_test:
        _show_detection_check(board, "calibration frame")
    if run_fresh:
        _fresh_frame_check(calibration)
    st.success("Calibration is saved. The system is ready for object detection (Live Detection page).")
    st.button("Continue to Live Detection", on_click=lambda: st.session_state.update(page="Live Detection"))


'''

TEST_CODE = r'''"""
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
'''

OLD_TAIL = re.compile(r"    calibration = st\.session_state\.calibration\n    if calibration is not None:\n.*?(?=^def |^# -{5,}|^PAGE_FUNCTIONS|\Z)",
                      re.S | re.M)
PAGE_FUNCTION = re.compile(r"^def page_calibration\(.*?(?=^def |^# -{5,}|^PAGE_FUNCTIONS|\Z)", re.S | re.M)
NEW_TAIL = "    calibration = st.session_state.calibration\n    if calibration is not None:\n        _calibration_diagnostics(frame, calibration)\n\n\n"


class PatchError(Exception):
    pass


def patch_module(src):
    if "calibration_report" in src:
        raise PatchError("click_calibration.py already contains the diagnostics.")
    for name in ("import math", "import cv2", "import numpy as np", "load_corners", "from src.board.board_selection import"):
        if name not in src:
            raise PatchError(f"'{name}' not found in click_calibration.py.")
    new = src.rstrip("\n") + "\n" + DIAGNOSTICS_CODE
    compile(new, str(MODULE), "exec")
    return new


def patch_app(src):
    if "_calibration_diagnostics" in src:
        raise PatchError("streamlit_app.py already contains the calibration diagnostics.")
    for name in ("def _apply_calibration(", "def build_manager(", "draw_corners_preview", "def _reset_calibration_points("):
        if name not in src:
            raise PatchError(f"'{name}' not found in streamlit_app.py.")
    page = PAGE_FUNCTION.search(src)
    if not page:
        raise PatchError("Could not read page_calibration() in streamlit_app.py.")
    tail = OLD_TAIL.search(page.group(0))
    if not tail:
        raise PatchError("The end of page_calibration() is not in the expected form.")
    new_page = page.group(0)[:tail.start()] + NEW_TAIL
    new = src[:page.start()] + PAGE_HELPERS_CODE + new_page + src[page.end():]
    compile(new, str(APP), "exec")
    return new


def main():
    for path in (MODULE, APP):
        if not path.is_file():
            sys.exit(f"STOP: {path} not found. Run this from D:\\FairStrike_Final.")
        if path.with_name(path.name + ".backup6").exists():
            sys.exit(f"STOP: {path.name}.backup6 already exists. I will not overwrite a backup.")
    if TESTS.exists():
        sys.exit(f"STOP: {TESTS} already exists. Nothing was changed.")
    module_text, app_text = MODULE.read_text(encoding="utf-8"), APP.read_text(encoding="utf-8")
    try:
        new_module, new_app = patch_module(module_text), patch_app(app_text)
        compile(TEST_CODE, str(TESTS), "exec")
    except (PatchError, SyntaxError) as error:
        print(f"STOP: nothing was changed.\nReason: {error}")
        print("\n--- page_calibration() as it is now in streamlit_app.py ---")
        found = PAGE_FUNCTION.search(app_text)
        print(found.group(0) if found else "(function not found)")
        sys.exit(1)

    MODULE.with_name(MODULE.name + ".backup6").write_text(module_text, encoding="utf-8")
    APP.with_name(APP.name + ".backup6").write_text(app_text, encoding="utf-8")
    MODULE.write_text(new_module, encoding="utf-8")
    APP.write_text(new_app, encoding="utf-8")
    TESTS.write_text(TEST_CODE, encoding="utf-8")
    print("Edited:  src/board/click_calibration.py, src/app/streamlit_app.py   (backups: *.backup6)")
    print("Created: tests/test_calibration_diagnostics.py")

    files = [str(MODULE), str(APP), str(TESTS)]
    print("\nRunning: python -m py_compile " + " ".join(files))
    if subprocess.call([sys.executable, "-m", "py_compile", *files]) != 0:
        sys.exit("STOP: a file does not compile. Restore the *.backup6 files and send me this output.")
    print("OK: all files compile")
    print("\nRunning: python -m pytest -q tests/test_calibration_diagnostics.py tests/test_click_calibration.py tests/test_app.py\n")
    focused = subprocess.call([sys.executable, "-m", "pytest", "-q", "tests/test_calibration_diagnostics.py",
                               "tests/test_click_calibration.py", "tests/test_app.py"])
    print("\nRunning the full suite: python -m pytest -q\n")
    full = subprocess.call([sys.executable, "-m", "pytest", "-q"])
    sys.exit(focused or full)


if __name__ == "__main__":
    main()
