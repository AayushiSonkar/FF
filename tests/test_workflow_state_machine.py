"""
tests/test_workflow_state_machine.py

Step 3 workflow state-machine, readiness-guard, invalidation, rerun-safety,
out-of-order navigation, and full end-to-end tests (synthetic AppTest + fake devices).
"""
from __future__ import annotations

from pathlib import Path
import sys
import types
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.game_manager import create_game, load_game, list_game_ids
from tests.conftest import make_board

APP_PATH = str(ROOT / "src" / "app" / "streamlit_app.py")

ALL_PAGES = [
    "Home", "Login / Register", "Player Profile", "Player Management",
    "Start Game", "Camera/Board", "Calibration",
    "Live Detection", "Scoreboard & Turn", "Shot Result", "Foul Result",
    "Match Results", "Evidence", "Game History", "Player Statistics",
    "Firebase Status", "Settings/About",
]

REVIEW_AND_SYSTEM_PAGES = [
    "Home", "Match Results", "Evidence", "Game History",
    "Player Statistics", "Firebase Status", "Settings/About",
]


def _make_fake_clicks(coords):
    class FakeClicks:
        def __init__(self, pts):
            self.pts = list(pts)
            self.last = {}

        def __call__(self, img, width=None, key=None):
            if self.pts:
                x, y = self.pts.pop(0)
                w, h = img.size
                sx = int(round(x * (width or w) / w))
                sy = int(round(y * (width or w) / w))
                self.last[key] = {"x": sx, "y": sy}
            return self.last.get(key)

    return FakeClicks(coords)


class _FakeCapture:
    def __init__(self, mode, frame_factory=None):
        self.mode = mode
        self.released = False
        self._frame_factory = frame_factory or (lambda: make_board(striker=(300, 520), coins=[("black", (160, 160)), ("white", (430, 430))]))

    def isOpened(self):
        return self.mode != "closed" and not self.released

    def read(self):
        if self.mode == "ok":
            return True, self._frame_factory()
        return False, None

    def set(self, *args):
        return True

    def release(self):
        self.released = True


class _FakeDevices:
    def __init__(self, working, frame_factory=None):
        self.working = set(working)
        self.frame_factory = frame_factory

    def __call__(self, source, api):
        return _FakeCapture("ok" if source in self.working else "closed", self.frame_factory)


# ---------------------------------------------------------------------------
# 1. Explicit Stage Model & Idempotent Transitions (rerun-safe)
# ---------------------------------------------------------------------------

def test_stage_transitions_and_rerun_safety(tmp_path, monkeypatch):
    import src.workflow_state as ws
    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)

    state = {}
    assert ws.compute_stage(state) == ws.SessionStage.SETUP_PLAYERS

    # Selecting 2 players -> PLAYERS_READY (twice = idempotent)
    ws.transition_select_players(state, "p1", "DEEKSHA", "black", "p2", "Aayushi", "white")
    ws.transition_select_players(state, "p1", "DEEKSHA", "black", "p2", "Aayushi", "white")
    assert ws.compute_stage(state) == ws.SessionStage.PLAYERS_READY
    assert ws.players_ready(state) is True

    # Creating match -> MATCH_CREATED (twice with same match = no duplicate reset)
    game = create_game(tmp_path, player1_id="p1", player1_name="DEEKSHA", player2_id="p2", player2_name="Aayushi")
    assert ws.transition_create_match(state, game) is True
    assert ws.transition_create_match(state, game) is False  # rerun-safe: already created
    assert ws.compute_stage(state) == ws.SessionStage.MATCH_CREATED

    # Delivering valid camera frame -> CAMERA_READY (identical frame twice = idempotent)
    board_img = make_board(striker=(300, 520), coins=[("black", (200, 200))])
    assert ws.transition_new_board_frame(state, board_img, "camera 1") is True
    assert ws.transition_new_board_frame(state, board_img, "camera 1") is False  # rerun-safe
    assert ws.compute_stage(state) == ws.SessionStage.CAMERA_READY

    # Applying valid calibration -> CALIBRATED
    corners = [[0, 0], [599, 0], [599, 599], [0, 599]]
    ok, msg = ws.transition_apply_calibration(state, board_img, corners)
    assert ok, msg
    assert ws.compute_stage(state) == ws.SessionStage.CALIBRATED

    # Start live -> Stop Camera must NOT end match or erase scores!
    assert ws.transition_start_live(state) is True
    assert ws.compute_stage(state) == ws.SessionStage.LIVE_RUNNING
    assert ws.transition_stop_camera(state) is True
    assert ws.transition_stop_camera(state) is False  # rerun-safe
    assert state["live_active"] is False
    assert state["game"] is game
    assert ws.compute_stage(state) == ws.SessionStage.CALIBRATED

    # End match -> MATCH_ENDED (calling twice changes state once)
    ok1, _ = ws.transition_end_match(state, games_dir=tmp_path)
    ok2, _ = ws.transition_end_match(state, games_dir=tmp_path)
    assert ok1 is True and ok2 is False
    assert ws.compute_stage(state) == ws.SessionStage.MATCH_ENDED


def test_invalidation_on_camera_change_new_frame_and_new_match(tmp_path, monkeypatch):
    import src.workflow_state as ws
    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)

    state = {}
    game = create_game(tmp_path, player1_name="DEEKSHA", player2_name="Aayushi")
    ws.transition_create_match(state, game)
    board_img = make_board(striker=(300, 520))
    ws.transition_new_board_frame(state, board_img, "camera 1")
    ws.transition_apply_calibration(state, board_img, [[0, 0], [599, 0], [599, 599], [0, 599]])
    assert state.get("calibration") is not None and state.get("pipeline") is not None

    # 1. New shifted/non-board frame invalidates calibration & pipeline cleanly
    shifted = np.full((600, 600, 3), 240, np.uint8)
    ws.transition_new_board_frame(state, shifted, "camera 1")
    assert state["calibration"] is None
    assert state["pipeline"] is None
    assert state["game"] is game  # match NOT erased

    # 2. Re-calibrate on valid board, then change camera index -> clears calibration, frame, pipeline
    ws.transition_new_board_frame(state, board_img, "camera 1")
    ws.transition_apply_calibration(state, board_img, [[0, 0], [599, 0], [599, 599], [0, 599]])
    state["camera_select_index"] = 1
    assert ws.transition_camera_changed(state, 2) is True
    assert state["calibration"] is None and state["frame"] is None and state["pipeline"] is None
    assert ws.transition_camera_changed(state, 2) is False  # idempotent

    # 3. Valid saved setup reused cleanly on new match when current frame still validates as board
    ws.transition_new_board_frame(state, board_img, "camera 2")
    ws.transition_apply_calibration(state, board_img, [[0, 0], [599, 0], [599, 599], [0, 599]])
    game2 = create_game(tmp_path, player1_name="DEEKSHA", player2_name="Aayushi")
    ws.transition_create_match(state, game2)
    assert state["game"] is game2
    assert state["calibration"] is not None  # valid setup reused on matching verified board frame


# ---------------------------------------------------------------------------
# 2. Out-of-order guards & AppTest verification across ALL 17 pages
# ---------------------------------------------------------------------------

def test_out_of_order_guards_block_unready_pages(tmp_path, monkeypatch):
    import src.workflow_state as ws
    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)

    # Fresh empty session: match & protected pages must show guard and zero exceptions
    for page in ("Calibration", "Live Detection", "Scoreboard & Turn", "Shot Result", "Foul Result"):
        app = AppTest.from_file(APP_PATH, default_timeout=30)
        app.run()
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f"Exception on out-of-order page {page}: {app.exception}"
        assert len(app.warning) + len(app.info) > 0, f"Expected missing-prerequisite prompt on {page}"
        # Ensure Scoreboard never silently loaded an old game or showed active controls
        if page == "Scoreboard & Turn":
            assert app.session_state["game"] is None

    # After Start Game ONLY (no Camera/Board, no Calibration) -> Live Detection must NOT auto-enable!
    # Even if stale saved calibration exists on disk!
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    g = create_game(tmp_path, player1_name="DEEKSHA", player2_name="Aayushi")
    # Save stale corners in game folder without capturing frame
    from src.board.board_selection import save_corners
    save_corners(g.game_id, [[10, 10], [580, 10], [580, 580], [10, 580]])
    app.session_state["game"] = g
    app.sidebar.radio[0].set_value("Live Detection").run()
    assert not app.exception
    assert app.session_state["pipeline"] is None, "Must NOT auto-enable Live Detection without verified board frame"
    assert any("camera" in w.value.lower() or "calibrate" in w.value.lower() or "board frame" in w.value.lower() for w in app.warning)


def test_review_pages_work_without_live_session(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)
    for page in REVIEW_AND_SYSTEM_PAGES:
        app = AppTest.from_file(APP_PATH, default_timeout=30)
        app.run()
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, f"Review/System page {page} failed without live session"
        # Match Results on fresh empty disk must NOT show frightening Synchronization Error
        if page == "Match Results":
            assert not app.error


def test_grouped_navigation_sidebar_preserves_all_pages():
    import src.app.streamlit_app as sa
    import src.workflow_state as ws

    assert sa.PAGES == ALL_PAGES
    grouped_pages = [p for plist in ws.PAGE_GROUPS.values() for p in plist]
    assert set(grouped_pages) == set(ALL_PAGES)
    assert len(grouped_pages) == len(ALL_PAGES)


# ---------------------------------------------------------------------------
# 3. Full End-to-End In-Order Flow with Fake Camera & Fake Clicks
# ---------------------------------------------------------------------------

def test_full_in_order_flow_players_match_camera_calib_live_result_history(tmp_path, monkeypatch):
    import src.camera.phone_camera as phone_camera
    import src.player_manager as pm
    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)
    monkeypatch.setattr(pm, "PLAYERS_DIR", tmp_path / "players")
    (tmp_path / "players").mkdir(exist_ok=True)
    monkeypatch.setattr(
        phone_camera,
        "default_capture_factory",
        _FakeDevices(working={1}, frame_factory=lambda: make_board(striker=(300, 520), coins=[("black", (160, 160)), ("white", (430, 430))])),
    )
    fake_clicks = _make_fake_clicks([(0, 0), (599, 0), (599, 599), (0, 599)])
    mod = types.ModuleType("streamlit_image_coordinates")
    mod.streamlit_image_coordinates = fake_clicks
    monkeypatch.setitem(sys.modules, "streamlit_image_coordinates", mod)

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()

    # Step 1 & 2: Start Game -> create match
    app.sidebar.radio[0].set_value("Start Game").run()
    next(b for b in app.button if b.label == "Start a new game").click().run()
    assert app.session_state["game"] is not None
    gid = app.session_state["game"].game_id

    # Step 3: Camera/Board -> detect fake camera 1 & capture board frame
    app.sidebar.radio[0].set_value("Camera/Board").run()
    next(b for b in app.button if b.label == "Detect Cameras").click().run()
    next(b for b in app.button if b.label == "Capture Board Frame").click().run()
    assert app.session_state["frame"] is not None

    # Step 4: Calibration -> 4 fake clicks -> Apply Calibration
    app.sidebar.radio[0].set_value("Calibration").run()
    # Trigger remaining fake clicks if component yielded 1 per rerun
    for _ in range(4):
        pts = app.session_state["calib_points"] if "calib_points" in app.session_state else []
        if len(pts) >= 4:
            break
        app.run()
    next(b for b in app.button if b.label == "Apply Calibration").click().run()
    assert app.session_state["calibration"] is not None
    assert app.session_state["pipeline"] is not None

    # Step 5: Live Detection -> Analyze Frame cleanly (no shot yet -> NO_SHOT state!)
    app.sidebar.radio[0].set_value("Live Detection").run()
    assert not app.exception
    next(b for b in app.button if "Analyze Frame" in b.label).click().run()
    assert app.session_state["last_result"] is not None
    assert app.session_state["last_result"].ui_state == "NO_SHOT"

    # Simulate 1 verified shot on pipeline -> check Shot Result & Match Results & Game History
    pipe = app.session_state["pipeline"]
    for _ in range(4):
        pipe.process_board_view(make_board(striker=(300, 520), coins=[("black", (140, 140)), ("white", (430, 430))]))
    for sxy, cxy in [((255, 440), (105, 105)), ((210, 350), (62, 62)), ((185, 295), None)]:
        cl = [("white", (430, 430))] + ([("black", cxy)] if cxy else [])
        pipe.process_board_view(make_board(striker=sxy, coins=cl))
    done = None
    for _ in range(6):
        out = pipe.process_board_view(make_board(striker=(185, 295), coins=[("white", (430, 430))]))
        done = out if out.shot is not None else done
    assert done is not None
    app.session_state["last_result"] = done
    app.session_state["last_shot_result"] = done

    # Step 6: Shot Result & Match Results & Game History
    app.sidebar.radio[0].set_value("Shot Result").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Match Results").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Game History").run()
    assert not app.exception
    assert gid in list_game_ids(tmp_path)
