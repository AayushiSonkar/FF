"""
SMOKE TEST (synthetic): every Streamlit page renders without an exception (Streamlit AppTest, headless).
The first tests press no buttons, so no camera, Firebase or game folder is touched. Later tests use FAKE cameras.
"""

from pathlib import Path

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "app" / "streamlit_app.py")
PAGES = [
    "Home",
    "Login / Register",
    "Player Profile",
    "Player Management",
    "Start Game",
    "Live Detection",
    "Scoreboard & Turn",
    "Shot Result",
    "Foul Result",
    "Match Results",
    "Evidence",
    "Game History",
    "Player Statistics",
    "Firebase Status",
    "Settings/About",
]


def test_importing_app_module_has_no_side_effects():
    import importlib
    module = importlib.import_module("src.app.streamlit_app")
    assert module.PAGES == PAGES


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_exception(page):
    app = streamlit_testing.AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    assert not app.exception
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception


# ---------------------------------------------------------------------------------------------
# UI flow tests with FAKE cameras (synthetic). They prove the UI wiring, not real hardware.
# ---------------------------------------------------------------------------------------------
import cv2  # noqa: E402
import numpy as np  # noqa: E402


class _FakeCapture:
    def __init__(self, mode):
        self.mode, self.released = mode, False

    def isOpened(self):
        return self.mode != "closed" and not self.released

    def read(self):
        if self.mode == "ok":
            return True, np.full((480, 640, 3), 120, np.uint8)
        return False, None

    def set(self, *args):
        return True

    def release(self):
        self.released = True


class _FakeDevices:
    def __init__(self, working):
        self.working, self.created, self.sources = set(working), [], []

    def __call__(self, source, api):
        self.sources.append(source)
        capture = _FakeCapture("ok" if source in self.working else "closed")
        self.created.append(capture)
        return capture


def _button(app, label):
    return next(b for b in app.button if b.label == label)


def _open_live_camera_page(monkeypatch, devices, tmp_path=None):
    import src.camera.phone_camera as phone_camera
    from src import config
    from src.game_manager import create_game

    if tmp_path is not None:
        monkeypatch.setattr(config, "GAMES_DIR", tmp_path)
    monkeypatch.setattr(phone_camera, "default_capture_factory", devices)
    app = streamlit_testing.AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    app.session_state["game"] = create_game(tmp_path or config.GAMES_DIR, player1_name="P1", player2_name="P2")
    app.sidebar.radio[0].set_value("Live Detection").run()
    return app


def test_detect_select_and_test_camera_inside_live_detection(monkeypatch, tmp_path):
    devices = _FakeDevices(working={1})
    app = _open_live_camera_page(monkeypatch, devices, tmp_path)
    assert not any(c.isOpened() for c in devices.created)  # page load opens no camera

    next(b for b in app.button if b.label == "Scan Connected Cameras").click().run()
    assert app.session_state.camera_select_index == 1  # first camera that really delivered a frame
    devices.sources.clear()

    _button(app, "🔌 Test Video Stream").click().run()
    assert set(devices.sources) == {1}  # the selected index reached OpenCV
    assert any("real frame" in s.value for s in app.success)
    assert app.session_state.camera_status.startswith("Connected")
    assert all(c.released for c in devices.created)  # nothing left open


def test_selected_camera_survives_page_changes(monkeypatch, tmp_path):
    app = _open_live_camera_page(monkeypatch, _FakeDevices(working={2}), tmp_path)
    next(b for b in app.button if b.label == "Scan Connected Cameras").click().run()
    assert app.session_state.camera_select_index == 2
    app.sidebar.radio[0].set_value("Settings/About").run()
    app.sidebar.radio[0].set_value("Live Detection").run()
    assert app.session_state.camera_select_index == 2


def test_camera_without_frames_shows_an_error_and_never_fake_success(monkeypatch, tmp_path):
    devices = _FakeDevices(working=set())
    app = _open_live_camera_page(monkeypatch, devices, tmp_path)
    _button(app, "🔌 Test Video Stream").click().run()
    assert app.error and not any("real frame" in s.value for s in app.success)
    assert app.session_state.camera_status == "No frame received"
    assert all(c.released for c in devices.created)


def test_ui_text_has_no_hinglish():
    import re
    source = Path(APP_PATH).read_text(encoding="utf-8")
    words = r"\b(nahi|karo|karein|kiya|hua|chahiye|dikh|mila|chalao|gaya|sakta|sirf|pehle|abhi|koi|saari|hai)\b"
    quoted = re.findall(r'"[^"\n]*"', source)
    assert [q for q in quoted if re.search(words, q, re.IGNORECASE)] == []
