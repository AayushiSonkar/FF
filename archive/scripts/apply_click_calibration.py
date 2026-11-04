"""
apply_click_calibration.py  -  one-off helper (delete it afterwards).

Replaces the calibration step with a stable 4-corner calibration by CLICKING on the board image inside the
Streamlit page. No OpenCV window (no cv2.imshow), no X/Y number boxes.

WHAT IT CHANGES (everything is checked in memory first; if anything is not found NOTHING is written)
  NEW  src/board/click_calibration.py      logic only (click -> frame coordinates, order check, drawing, saved list)
  NEW  tests/test_click_calibration.py     tests (pure logic + Streamlit flow with a fake click component)
  EDIT src/app/streamlit_app.py            page_calibration() replaced by the click version; the old number-box
                                           helpers (_corner_inputs, _default_corners, _auto_detect_button) removed.
                                           _apply_calibration() (validate + perspective + save) is reused, unchanged.
  EDIT requirements.txt                    adds:  streamlit-image-coordinates==0.1.9   (free, MIT license)
  Backups: streamlit_app.py.backup4 and requirements.txt.backup4

The calibration maths (compute_calibration, validate_corners, save_corners) is NOT touched.
At the end it runs:  python -m py_compile <files>   and   python -m pytest -q tests/test_click_calibration.py tests/test_app.py

Run from the project root, .venv active:   python apply_click_calibration.py
"""

import re
import subprocess
import sys
from pathlib import Path

MODULE = Path("src/board/click_calibration.py")
TESTS = Path("tests/test_click_calibration.py")
APP = Path("src/app/streamlit_app.py")
REQUIREMENTS = Path("requirements.txt")
PACKAGE_LINE = "streamlit-image-coordinates==0.1.9"

MODULE_CODE = r'''"""
FairStrike - click_calibration.py
Logic for the 4-corner calibration by CLICKING on the board image inside the Streamlit page (no OpenCV popup window).

This module has NO Streamlit code. It only does:
- convert a click on the displayed (possibly resized) image to ORIGINAL frame coordinates
- remember clicks (ignore repeats of the same click and clicks after the 4th point)
- check the 4 points (enough points, not crossing each other, not too close) and then reuse the EXISTING
  validate_corners() of board_selection.py. The perspective maths stays in board_calibration.py.
- draw numbered points and connecting lines
- find calibrations saved by earlier games, so calibration can be a one-time setup
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src import config
from src.board.board_selection import load_corners, validate_corners

CORNER_NAMES = ["TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT"]
CORNER_SHORT = ["TL", "TR", "BR", "BL"]
MAX_POINTS = 4
MIN_POINT_DISTANCE = 10.0  # pixels in the original frame

Point = Tuple[float, float]


def click_to_frame_point(click: Optional[Dict], frame_shape: Sequence[int]) -> Optional[Point]:
    """
    Convert a click on the DISPLAYED image to a point in the ORIGINAL frame.
    `click` is what the click component returns: x, y and the displayed width and height.
    """
    if not click:
        return None
    try:
        x, y = float(click["x"]), float(click["y"])
    except (KeyError, TypeError, ValueError):
        return None
    frame_height, frame_width = frame_shape[:2]
    shown_width = float(click.get("width") or frame_width)
    shown_height = float(click.get("height") or frame_height)
    if shown_width <= 0 or shown_height <= 0:
        return None
    frame_x = min(max(x * frame_width / shown_width, 0.0), frame_width - 1.0)
    frame_y = min(max(y * frame_height / shown_height, 0.0), frame_height - 1.0)
    return round(frame_x, 1), round(frame_y, 1)


def click_signature(click: Optional[Dict]) -> Optional[tuple]:
    """Identity of a click, so the same click is not counted again when Streamlit reruns."""
    if not click:
        return None
    return tuple(click.get(key) for key in ("x", "y", "width", "height", "unix_time"))


@dataclass
class ClickResult:
    points: List[Point]
    signature: Optional[tuple]
    message: str = ""
    level: str = "info"  # "info" or "warning"
    added: bool = False


def register_click(points: Sequence[Point], last_signature: Optional[tuple], click: Optional[Dict],
                   frame_shape: Sequence[int]) -> ClickResult:
    """Add a click as the next corner. Repeated clicks and clicks after the 4th point are ignored."""
    current = list(points)
    signature = click_signature(click)
    if signature is None or signature == last_signature:
        return ClickResult(current, last_signature)
    if len(current) >= MAX_POINTS:
        return ClickResult(current, signature, "4 points are already selected. Press 'Reset Points' to choose again.",
                           "warning")
    point = click_to_frame_point(click, frame_shape)
    if point is None:
        return ClickResult(current, signature)
    current.append(point)
    number = len(current)
    message = f"Point {number} saved ({CORNER_NAMES[number - 1]}) at x={point[0]:.0f}, y={point[1]:.0f}."
    return ClickResult(current, signature, message, "info", True)


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    """True if the segments a-b and c-d cross each other."""
    return (_orientation(a, b, c) * _orientation(a, b, d) < 0) and (_orientation(c, d, a) * _orientation(c, d, b) < 0)


def polygon_self_intersects(points: Sequence[Point]) -> bool:
    """For 4 points in click order: do the opposite sides cross (a 'bow-tie')? That means a wrong click order."""
    p = list(points)
    return segments_cross(p[0], p[1], p[2], p[3]) or segments_cross(p[1], p[2], p[3], p[0])


def validate_click_corners(points: Sequence[Point], frame_shape: Sequence[int]) -> np.ndarray:
    """
    Check the clicked points and return the 4 corners ordered TL, TR, BR, BL (original frame coordinates).
    Raises ValueError with a clear message. Bounds and area are checked by the existing validate_corners().
    """
    count = len(points)
    if count < MAX_POINTS:
        raise ValueError(f"Please select 4 corners ({count} of 4 selected).")
    if count > MAX_POINTS:
        raise ValueError("More than 4 points are selected. Press 'Reset Points' and select the 4 corners again.")
    for i in range(MAX_POINTS):
        for j in range(i + 1, MAX_POINTS):
            if math.dist(points[i], points[j]) < MIN_POINT_DISTANCE:
                raise ValueError(f"Points {i + 1} and {j + 1} are almost at the same place. Press 'Reset Points'.")
    if polygon_self_intersects(points):
        raise ValueError("The lines between the points cross each other. Click the corners in order around the board: "
                         "TOP-LEFT, TOP-RIGHT, BOTTOM-RIGHT, BOTTOM-LEFT.")
    return validate_corners(points, frame_shape)


def draw_click_points(frame: np.ndarray, points: Sequence[Point]) -> np.ndarray:
    """Copy of the frame with numbered points and the connecting lines (the 4th point closes the shape)."""
    image = frame.copy()
    pixels = [(int(round(x)), int(round(y))) for x, y in points]
    for start, end in zip(pixels, pixels[1:]):
        cv2.line(image, start, end, (0, 255, 0), 2)
    if len(pixels) == MAX_POINTS:
        cv2.line(image, pixels[-1], pixels[0], (0, 255, 0), 2)
    for number, (x, y) in enumerate(pixels, start=1):
        cv2.circle(image, (x, y), 8, (255, 255, 255), -1)
        cv2.circle(image, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(image, f"{number} {CORNER_SHORT[number - 1]}", (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return image


@dataclass
class SavedCalibration:
    game_id: str
    corners: np.ndarray = field(repr=False)


def find_saved_calibrations(games_dir: Optional[Path] = None) -> List[SavedCalibration]:
    """Calibrations saved by earlier games (board_corners.json), newest game first."""
    base = Path(games_dir) if games_dir else config.GAMES_DIR
    if not base.is_dir():
        return []
    found = []
    for folder in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True):
        corners = load_corners(folder.name, base)
        if corners is not None:
            found.append(SavedCalibration(folder.name, corners))
    return found
'''

TEST_CODE = r'''"""
UNIT / UI-FLOW TEST (synthetic): 4-corner calibration by clicking on the board image in Streamlit.
The click component is replaced by a fake that sends scripted clicks (a real browser click is NOT tested here).
"""

import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from src import config
from src.board.board_calibration import compute_calibration
from src.board.board_selection import save_corners
from src.board.click_calibration import (
    click_to_frame_point,
    draw_click_points,
    find_saved_calibrations,
    polygon_self_intersects,
    register_click,
    validate_click_corners,
)

SHAPE = (480, 640, 3)
CORNERS = [(267, 199), (417, 219), (397, 364), (250, 347)]  # TL, TR, BR, BL of the real board frame (game_014)


def shown(point, scale=1.25):
    """What the click component reports when the 640x480 frame is displayed 800 px wide (scale 1.25)."""
    return {"x": point[0] * scale, "y": point[1] * scale, "width": 640 * scale, "height": 480 * scale}


# ----------------------------------------------------------------------------------------- pure logic
def test_click_on_the_resized_image_is_converted_to_original_frame_coordinates():
    assert click_to_frame_point({"x": 400, "y": 300, "width": 800, "height": 600}, SHAPE) == (320.0, 240.0)
    assert click_to_frame_point({"x": 333.75, "y": 248.75, "width": 800, "height": 600}, SHAPE) == (267.0, 199.0)
    assert click_to_frame_point({"x": 5000, "y": -20, "width": 800, "height": 600}, SHAPE) == (639.0, 0.0)  # clipped
    assert click_to_frame_point({"x": 10, "y": 10}, SHAPE) == (10.0, 10.0)  # unscaled click
    assert click_to_frame_point(None, SHAPE) is None and click_to_frame_point({"x": "a", "y": 1}, SHAPE) is None


def test_clicks_are_collected_in_order_and_repeats_are_ignored():
    points, last = [], None
    for number, corner in enumerate(CORNERS, start=1):
        result = register_click(points, last, shown(corner), SHAPE)
        assert result.added and f"Point {number}" in result.message
        points, last = result.points, result.signature
        again = register_click(points, last, shown(corner), SHAPE)  # Streamlit rerun returns the same click
        assert not again.added and again.points == points
    assert [tuple(p) for p in points] == [(float(x), float(y)) for x, y in CORNERS]


def test_a_fifth_click_is_ignored_with_a_warning():
    points = [(float(x), float(y)) for x, y in CORNERS]
    result = register_click(points, None, shown((100, 100)), SHAPE)
    assert not result.added and result.points == points and result.level == "warning"
    assert "Reset Points" in result.message


def test_self_crossing_order_is_detected():
    assert not polygon_self_intersects(CORNERS)                      # clockwise from top-left
    assert not polygon_self_intersects(CORNERS[::-1])                # counter-clockwise is fine
    assert not polygon_self_intersects(CORNERS[1:] + CORNERS[:1])    # starting at another corner is fine
    assert polygon_self_intersects([CORNERS[0], CORNERS[2], CORNERS[1], CORNERS[3]])  # bow-tie


def test_validate_click_corners_returns_ordered_corners_and_clear_errors():
    ordered = validate_click_corners(CORNERS[2:] + CORNERS[:2], SHAPE)  # user started at bottom-right
    assert np.allclose(ordered, np.array(CORNERS, dtype=np.float32))
    with pytest.raises(ValueError, match="select 4 corners"):
        validate_click_corners(CORNERS[:3], SHAPE)
    with pytest.raises(ValueError, match="More than 4"):
        validate_click_corners(CORNERS + [(300, 300)], SHAPE)
    with pytest.raises(ValueError, match="cross"):
        validate_click_corners([CORNERS[0], CORNERS[2], CORNERS[1], CORNERS[3]], SHAPE)
    with pytest.raises(ValueError, match="same place"):
        validate_click_corners([CORNERS[0], CORNERS[0], CORNERS[2], CORNERS[3]], SHAPE)
    with pytest.raises(ValueError):
        validate_click_corners([(0, 0), (700, 0), (700, 400), (0, 400)], SHAPE)  # outside the 640 px frame


def test_clicked_corners_work_with_the_existing_perspective_calibration():
    calibration = compute_calibration(validate_click_corners(CORNERS, SHAPE))
    assert calibration.warp(np.zeros(SHAPE, np.uint8)).shape == (600, 600, 3)


def test_draw_click_points_draws_on_a_copy_and_closes_the_shape_after_4_points():
    frame = np.zeros(SHAPE, np.uint8)
    partial = draw_click_points(frame, CORNERS[:2])
    full = draw_click_points(frame, CORNERS)
    assert not frame.any() and partial.any() and full.any()
    assert full[(CORNERS[3][1] + CORNERS[0][1]) // 2, (CORNERS[3][0] + CORNERS[0][0]) // 2].any()  # closing line


def test_saved_calibrations_of_earlier_games_are_found(tmp_path):
    save_corners("game_001", CORNERS, games_dir=tmp_path)
    (tmp_path / "game_002").mkdir()  # a game without calibration
    save_corners("game_003", CORNERS, games_dir=tmp_path)
    assert [s.game_id for s in find_saved_calibrations(tmp_path)] == ["game_003", "game_001"]
    assert find_saved_calibrations(tmp_path / "missing") == []


# ----------------------------------------------------------------------------- Streamlit page (fake click component)
APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "app" / "streamlit_app.py")


class FakeClicks:
    """
    Replaces streamlit_image_coordinates. Like the real component it remembers the last click PER KEY, and a new key
    (used by 'Reset Points') starts with None. Scripted clicks are returned one per call.
    """

    def __init__(self, clicks):
        self.clicks, self.calls, self.last_by_key = list(clicks), 0, {}

    def __call__(self, source, width=None, key=None, **kwargs):
        self.calls += 1
        if self.clicks:
            self.last_by_key[key] = self.clicks.pop(0)
        return self.last_by_key.get(key)


@pytest.fixture
def calibration_page(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    from src.game_manager import create_game

    def make(clicks):
        fake = FakeClicks(clicks)
        module = types.ModuleType("streamlit_image_coordinates")
        module.streamlit_image_coordinates = fake
        monkeypatch.setitem(sys.modules, "streamlit_image_coordinates", module)
        monkeypatch.setattr(config, "GAMES_DIR", tmp_path)
        frame = np.full(SHAPE, (60, 120, 160), np.uint8)
        app = AppTest.from_file(APP_PATH, default_timeout=30)
        app.run()
        app.session_state.game = create_game(tmp_path)
        app.session_state.frame = frame
        app.sidebar.radio[0].set_value("Calibration").run()
        return app, fake, tmp_path

    return make


def find_button(app, label):
    return next(b for b in app.button if b.label == label)


def test_page_without_a_board_frame_says_to_capture_one_first(monkeypatch):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    app.sidebar.radio[0].set_value("Calibration").run()
    assert not app.exception
    assert any("start a new game" in w.value.lower() for w in app.warning)


def test_four_clicks_then_apply_saves_the_calibration_and_shows_the_preview(calibration_page):
    app, fake, folder = calibration_page([shown(c) for c in CORNERS])
    assert not app.exception
    assert [tuple(p) for p in app.session_state.calib_points] == [(float(x), float(y)) for x, y in CORNERS]
    find_button(app, "Apply Calibration").click().run()
    assert not app.exception
    game_id = app.session_state.game.game_id
    assert app.session_state.calibration is not None and app.session_state.pipeline is not None
    assert (folder / game_id / "board_corners.json").is_file() and (folder / game_id / "board_calibrated.jpg").is_file()
    assert any("ready for object detection" in s.value for s in app.success)


def test_apply_with_fewer_than_4_points_shows_an_error_and_saves_nothing(calibration_page):
    app, fake, folder = calibration_page([shown(c) for c in CORNERS[:2]])
    find_button(app, "Apply Calibration").click().run()
    assert any("select 4 corners" in e.value for e in app.error)
    assert app.session_state.calibration is None and not (folder / app.session_state.game.game_id / "board_corners.json").exists()


def test_wrong_click_order_is_rejected_and_the_previous_calibration_is_kept(calibration_page):
    app, fake, folder = calibration_page([shown(c) for c in (CORNERS[0], CORNERS[2], CORNERS[1], CORNERS[3])])
    previous = compute_calibration(CORNERS)
    app.session_state.calibration = previous
    find_button(app, "Apply Calibration").click().run()
    assert any("cross" in e.value for e in app.error)
    assert app.session_state.calibration is previous  # not overwritten


def test_reset_points_clears_the_selection(calibration_page):
    app, fake, folder = calibration_page([shown(c) for c in CORNERS[:3]])
    assert len(app.session_state.calib_points) == 3
    find_button(app, "Reset Points").click().run()
    assert app.session_state.calib_points == []


def test_extra_clicks_after_the_fourth_are_ignored(calibration_page):
    app, fake, folder = calibration_page([shown(c) for c in CORNERS] + [shown((100, 100))])
    app.run()
    assert len(app.session_state.calib_points) == 4


def test_missing_click_component_gives_a_clear_install_message(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    from src.game_manager import create_game

    monkeypatch.setitem(sys.modules, "streamlit_image_coordinates", None)  # simulates "not installed"
    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    app.session_state.game = create_game(tmp_path)
    app.session_state.frame = np.zeros(SHAPE, np.uint8)
    app.sidebar.radio[0].set_value("Calibration").run()
    assert any("pip install streamlit-image-coordinates" in e.value for e in app.error)


def test_page_has_no_number_inputs_for_calibration_and_no_opencv_window():
    source = Path(APP_PATH).read_text(encoding="utf-8")
    page = source[source.index("def page_calibration"):source.index("def _manual_striker_inputs")]
    assert "number_input" not in page and "imshow" not in source and "select_corners_with_mouse" not in source
'''

NEW_PAGE_CODE = r'''CALIBRATION_DISPLAY_WIDTH = 800  # the board image is shown this wide; clicks are converted back to the real frame size


def _reset_calibration_points() -> None:
    """Forget the clicked points. A new widget key also forgets the last click the component remembers."""
    st.session_state.calib_points = []
    st.session_state.calib_last_click = None
    st.session_state.calib_message = ""
    st.session_state.calib_widget_version = st.session_state.get("calib_widget_version", 0) + 1


def _calibration_auto_detect(frame: np.ndarray) -> None:
    """Optional helper: let the automatic board detection pre-fill the 4 points (you can still Reset and click)."""
    if st.button("Auto-detect corners (optional)"):
        result = detect_board(frame)
        if result.found:
            st.session_state.calib_points = [[float(x), float(y)] for x, y in result.corners]
            st.session_state.calib_last_click = None
            st.session_state.calib_message = f"{result.message} Check the numbered points on the image."
            st.session_state.calib_widget_version = st.session_state.get("calib_widget_version", 0) + 1
            st.rerun()
        else:
            st.session_state.calib_message = result.message


def _calibration_saved_panel(frame: np.ndarray) -> None:
    """Calibration is a one-time setup: reuse the corners saved by an earlier game."""
    from src.board.click_calibration import find_saved_calibrations

    saved = find_saved_calibrations()
    if not saved:
        return
    with st.expander("Reuse a saved calibration (setup is needed only once)"):
        chosen = st.selectbox("Saved calibration", [s.game_id for s in saved], key="calib_saved_choice")
        st.caption("Use this only if the camera and the board have not moved since that calibration.")
        if st.button("Use this saved calibration"):
            corners = next(s.corners for s in saved if s.game_id == chosen)
            _apply_calibration(frame, corners.tolist())


def page_calibration() -> None:
    st.header("Board Calibration")
    if not need_game():
        return
    frame = st.session_state.frame
    if frame is None:
        st.warning("No board frame yet. Please capture a board frame first (Camera/Board page).")
        return
    try:
        from streamlit_image_coordinates import streamlit_image_coordinates
    except ImportError:
        st.error("The click component is not installed. Run this in the terminal, then restart Streamlit: "
                 "pip install streamlit-image-coordinates==0.1.9")
        return
    from PIL import Image

    from src.board.click_calibration import (
        CORNER_NAMES,
        MAX_POINTS,
        draw_click_points,
        register_click,
        validate_click_corners,
    )

    for key, default in (("calib_points", []), ("calib_last_click", None), ("calib_message", ""),
                         ("calib_widget_version", 0), ("calib_frame_id", None)):
        st.session_state.setdefault(key, default)
    frame_id = hash(frame[::48, ::48].tobytes())
    if st.session_state.calib_frame_id != frame_id:  # a new board frame: start with a clean selection
        _reset_calibration_points()
        st.session_state.calib_frame_id = frame_id

    points = st.session_state.calib_points
    st.markdown("**Click the 4 corners of the wooden board in this order: 1 TOP-LEFT, 2 TOP-RIGHT, "
                "3 BOTTOM-RIGHT, 4 BOTTOM-LEFT** (outer corners of the playing surface, including the pocket corners).")
    next_hint = f" Next: {CORNER_NAMES[len(points)]}." if len(points) < MAX_POINTS else " All 4 corners selected."
    st.write(f"Selected {len(points)} of {MAX_POINTS} corners.{next_hint}")

    overlay = cv2.cvtColor(draw_click_points(frame, points), cv2.COLOR_BGR2RGB)
    click = streamlit_image_coordinates(Image.fromarray(overlay), width=CALIBRATION_DISPLAY_WIDTH,
                                        key=f"calib_click_{st.session_state.calib_widget_version}")
    result = register_click(points, st.session_state.calib_last_click, click, frame.shape)
    st.session_state.calib_last_click = result.signature
    if result.message:
        st.session_state.calib_message = result.message
    if result.added:
        st.session_state.calib_points = result.points
        st.rerun()  # draw the new point on the image
    if st.session_state.calib_message:
        (st.warning if result.level == "warning" and result.message else st.info)(st.session_state.calib_message)

    reset_col, apply_col, auto_col = st.columns(3)
    reset_col.button("Reset Points", on_click=_reset_calibration_points)
    apply_clicked = apply_col.button("Apply Calibration")
    with auto_col:
        _calibration_auto_detect(frame)
    if apply_clicked:
        try:
            corners = validate_click_corners(points, frame.shape)
        except ValueError as error:
            st.error(f"Calibration was not applied: {error}")  # a previous valid calibration stays untouched
        else:
            _apply_calibration(frame, corners.tolist())
    _calibration_saved_panel(frame)

    calibration = st.session_state.calibration
    if calibration is not None:
        st.subheader("Calibrated board preview")
        left, right = st.columns(2)
        left.image(draw_corners_preview(frame, calibration.corners), channels="BGR", caption="Selected corners")
        right.image(calibration.warp(frame), channels="BGR", caption="Calibrated (top-down) board")
        st.success("Calibration is saved. The system is ready for object detection (Live Detection page).")
        st.button("Continue to Live Detection", on_click=lambda: st.session_state.update(page="Live Detection"))


'''

REQUIRED_NAMES = ("def page_calibration(", "def _apply_calibration(", "def need_game(", "detect_board",
                  "draw_corners_preview", "import cv2", "import numpy as np", "import streamlit as st")
END_OF_FUNCTION = r"(?=^def |^# -{5,}|^PAGE_FUNCTIONS|\Z)"


class PatchError(Exception):
    pass


def _function(name):
    return re.compile(rf"^def {name}\(.*?{END_OF_FUNCTION}", re.S | re.M)


def patch_app(src):
    if "click_calibration" in src:
        raise PatchError("streamlit_app.py already uses the click calibration.")
    for name in REQUIRED_NAMES:
        if name not in src:
            raise PatchError(f"'{name}' not found in streamlit_app.py.")
    for name in ("_default_corners", "_corner_inputs", "_auto_detect_button"):  # old X/Y number-box helpers
        found = _function(name).search(src)
        if found:
            src = src[:found.start()] + src[found.end():]
    found = _function("page_calibration").search(src)
    if not found:
        raise PatchError("Could not read page_calibration() in streamlit_app.py.")
    src = src[:found.start()] + NEW_PAGE_CODE + src[found.end():]
    compile(src, str(APP), "exec")
    return src


def patch_requirements(text):
    if re.search(r"^streamlit-image-coordinates", text, re.M | re.I):
        return None
    return text.rstrip("\n") + "\n" + PACKAGE_LINE + "\n"


def main():
    if not APP.is_file():
        sys.exit(f"STOP: {APP} not found. Run this from D:\\FairStrike_Final.")
    if APP.with_name(APP.name + ".backup4").exists():
        sys.exit(f"STOP: {APP.name}.backup4 already exists. I will not overwrite a backup.")
    if REQUIREMENTS.is_file() and REQUIREMENTS.with_name(REQUIREMENTS.name + ".backup4").exists():
        sys.exit(f"STOP: {REQUIREMENTS.name}.backup4 already exists. I will not overwrite a backup.")
    for path in (MODULE, TESTS):
        if path.exists():
            sys.exit(f"STOP: {path} already exists. Nothing was changed.")

    app_text = APP.read_text(encoding="utf-8")
    requirements_text = REQUIREMENTS.read_text(encoding="utf-8") if REQUIREMENTS.is_file() else None
    try:
        new_app = patch_app(app_text)
        compile(MODULE_CODE, str(MODULE), "exec")
        compile(TEST_CODE, str(TESTS), "exec")
    except (PatchError, SyntaxError) as error:
        print(f"STOP: nothing was changed.\nReason: {error}")
        print("\n--- calibration related lines as they are now in streamlit_app.py ---")
        for number, line in enumerate(app_text.splitlines(), 1):
            if re.match(r"(def (page_calibration|_apply_calibration|_corner_inputs|_auto_detect_button|need_game)|import |from src\.board)", line):
                print(f"{number}: {line}")
        sys.exit(1)

    APP.with_name(APP.name + ".backup4").write_text(app_text, encoding="utf-8")
    MODULE.write_text(MODULE_CODE, encoding="utf-8")
    TESTS.write_text(TEST_CODE, encoding="utf-8")
    APP.write_text(new_app, encoding="utf-8")
    changed = [str(MODULE), str(TESTS), str(APP)]
    if requirements_text is None:
        print("NOTE: requirements.txt not found. Add this line yourself:", PACKAGE_LINE)
    else:
        new_requirements = patch_requirements(requirements_text)
        if new_requirements is None:
            print("NOTE: requirements.txt already lists streamlit-image-coordinates.")
        else:
            REQUIREMENTS.with_name(REQUIREMENTS.name + ".backup4").write_text(requirements_text, encoding="utf-8")
            REQUIREMENTS.write_text(new_requirements, encoding="utf-8")
            print("Added to requirements.txt:", PACKAGE_LINE)
    print("Created: src/board/click_calibration.py, tests/test_click_calibration.py")
    print("Edited:  src/app/streamlit_app.py   (backup: streamlit_app.py.backup4)")
    leftovers = [f"{n}: {line.strip()}" for n, line in enumerate(new_app.splitlines(), 1)
                 if "imshow" in line or "select_corners_with_mouse" in line]
    if leftovers:
        print("WARNING: the app still mentions an OpenCV window:", *leftovers, sep="\n  ")

    print("\nRunning: python -m py_compile " + " ".join(changed))
    if subprocess.call([sys.executable, "-m", "py_compile", *changed]) != 0:
        sys.exit("STOP: a file does not compile. Restore the *.backup4 files and send me this output.")
    print("OK: all files compile")
    if subprocess.call([sys.executable, "-c", "import streamlit_image_coordinates"], stderr=subprocess.DEVNULL) != 0:
        print("\nIMPORTANT: the click component is not installed yet. Run this once, then restart Streamlit:")
        print("    pip install " + PACKAGE_LINE)
    print("\nRunning: python -m pytest -q tests/test_click_calibration.py tests/test_app.py\n")
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", "tests/test_click_calibration.py", "tests/test_app.py"]))


if __name__ == "__main__":
    main()
