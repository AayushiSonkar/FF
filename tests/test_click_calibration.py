"""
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
