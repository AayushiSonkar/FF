"""
tests/test_streamlit_no_nested_expanders.py

Regression & static AST guard against StreamlitAPIException:
"Expanders may not be nested inside other expanders."
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.game_manager import create_game
from src.workflow_state import ALL_PAGES

APP_PATH = str(ROOT / "src" / "app" / "streamlit_app.py")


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
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "expander"
        )

    violations: list[str] = []

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

        fn_uses_expander: dict[str, list[int]] = {}
        for fname, fnode in funcs.items():
            lines = [n.lineno for n in ast.walk(fnode) if _is_expander_call(n)]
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


def test_every_page_opens_in_fresh_session_without_exception(tmp_path, monkeypatch):
    """Fresh-session safety net: every one of the app pages renders cleanly without exception."""
    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)

    for page_name in ALL_PAGES:
        app = AppTest.from_file(APP_PATH, default_timeout=30)
        app.run()
        app.sidebar.radio[0].set_value(page_name).run()
        assert not app.exception, f"Fresh session raised exception on '{page_name}': {app.exception}"


def test_live_detection_with_active_game_renders_cleanly_without_nested_expanders(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)
    app = AppTest.from_file(APP_PATH, default_timeout=30)
    app.run()
    app.session_state["game"] = create_game(tmp_path, player1_name="DEEKSHA", player2_name="Aayushi")
    app.sidebar.radio[0].set_value("Live Detection").run()
    assert not app.exception
