"""
tests/test_streamlit_no_nested_expanders.py

Regression & static AST guard against StreamlitAPIException:
"Expanders may not be nested inside other expanders."
"""
from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.board.board_detection import BoardDetection
from src.game_manager import create_game
from tests.conftest import make_board

APP_PATH = str(ROOT / "src" / "app" / "streamlit_app.py")

ALL_PAGES = [
    "Home",
    "Login / Register",
    "Player Profile",
    "Player Management",
    "Start Game",
    "Camera/Board",
    "Calibration",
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


def test_no_nested_expanders_in_src_app():
    """Static AST check: no with st.expander inside another with st.expander anywhere in src/app."""
    app_dir = ROOT / "src" / "app"
    py_files = sorted(app_dir.rglob("*.py"))
    assert py_files

    def _call_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = _call_name(node.value)
            return f"{parent}.{node.attr}" if parent else node.attr
        return None

    def _is_expander_call(node: ast.AST) -> bool:
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "expander":
                return True
        return False

    violations: list[str] = []

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

        # Precompute whether any helper function itself invokes .expander(...)
        fn_uses_expander: dict[str, list[int]] = {}
        for fname, fnode in funcs.items():
            lines = [
                n.lineno
                for n in ast.walk(fnode)
                if _is_expander_call(n)
            ]
            if lines:
                fn_uses_expander[fname] = lines

        def _walk(node: ast.AST, fname: str, expander_stack: list[int]) -> None:
            if isinstance(node, ast.With):
                added: list[int] = []
                for item in node.items:
                    if _is_expander_call(item.context_expr):
                        if expander_stack:
                            violations.append(
                                f"{py_file.name}:{node.lineno} inside {fname}() "
                                f"(outer expander at L{expander_stack[-1]})"
                            )
                        added.append(node.lineno)
                new_stack = expander_stack + added
                for ch in ast.iter_child_nodes(node):
                    _walk(ch, fname, new_stack)
                return

            if isinstance(node, ast.Call) and expander_stack:
                cname = _call_name(node.func)
                if cname and cname in fn_uses_expander:
                    violations.append(
                        f"{py_file.name}:{node.lineno} inside {fname}() calls {cname}() "
                        f"which uses expander at L{fn_uses_expander[cname]} while L{expander_stack[-1]} is open"
                    )

            for ch in ast.iter_child_nodes(node):
                _walk(ch, fname, expander_stack)

        for fname, fnode in funcs.items():
            _walk(fnode, fname, [])

    assert not violations, "Nested expander(s) detected:\n" + "\n".join(violations)


def test_calibration_auto_detect_renders_without_nested_expander_exception(tmp_path, monkeypatch):
    """Click 'Auto Detect Board & Calibrate' on Calibration and assert zero exceptions + debug view rendered."""
    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)

    # Stub streamlit_image_coordinates so manual click fallback section renders cleanly in AppTest
    fake_coord_mod = types.ModuleType("streamlit_image_coordinates")
    fake_coord_mod.streamlit_image_coordinates = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "streamlit_image_coordinates", fake_coord_mod)

    # Deterministic synthetic board detection result
    def _fake_detect_board(_frame):
        return BoardDetection(
            found=True,
            corners=np.array([[10.0, 10.0], [589.0, 10.0], [589.0, 589.0], [10.0, 589.0]], dtype=np.float32),
            confidence=0.95,
            method="synthetic_test",
            message="Board detected (synthetic test)",
            candidates_count=1,
            debug_info=None,
        )

    import src.board.board_detection as bd
    monkeypatch.setattr(bd, "detect_board", _fake_detect_board)

    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()

    game = create_game(tmp_path, player1_name="DEEKSHA", player2_name="Aayushi")
    board_img = make_board(
        striker=(300, 520),
        coins=[
            ("black", (160, 160)),
            ("black", (200, 180)),
            ("white", (430, 430)),
            ("white", (400, 380)),
            ("queen", (300, 300)),
        ],
    )
    app.session_state["game"] = game
    app.session_state["frame"] = board_img
    app.session_state["frame_source"] = "synthetic camera frame"
    app.sidebar.radio[0].set_value("Calibration").run()
    assert not app.exception

    # Press "⚡ Auto Detect Board & Calibrate"
    auto_btn = next(b for b in app.button if "Auto Detect Board & Calibrate" in b.label)
    auto_btn.click().run()

    assert not app.exception, f"Unexpected exception after Auto Detect: {app.exception}"
    assert app.session_state["calibration"] is not None
    assert app.session_state["board_detect_debug"] is not None
    assert any("Calibration saved!" in s.value for s in app.success)

    # Confirm the Debug Visualization expander & image actually rendered cleanly
    debug_exp = next((e for e in app.expander if "Board Detection Debug Visualization" in e.label), None)
    assert debug_exp is not None, "Debug Visualization expander not rendered."
    assert len(debug_exp.children) >= 1
    assert "OpenCV Board Detection Debug View" in str(debug_exp.children[0].proto)
    # Confirm the rest of the Calibration page below the expander rendered too
    assert any("Calibration check" in sh.value for sh in app.subheader)


def test_every_page_opens_in_fresh_session_without_exception(tmp_path, monkeypatch):
    """Fresh-session safety net: every one of the 17 pages renders cleanly without exception."""
    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)

    for page_name in ALL_PAGES:
        app = AppTest.from_file(APP_PATH, default_timeout=30)
        app.run()
        app.sidebar.radio[0].set_value(page_name).run()
        assert not app.exception, f"Fresh session raised exception on '{page_name}': {app.exception}"
