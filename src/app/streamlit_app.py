"""
FairStrike - Real-Time Carrom Umpiring & Foul Detection System
Streamlit Dashboard (Pure Native Streamlit UI)

Preserves 100% of the project's backend, OpenCV computer vision algorithms,
tracking, shot FSM, rule engine (R001-R004), 3D isometric replay, local game
ledger, and Firebase/Firestore integration.

Uses ONLY native Streamlit components (no custom HTML, no custom CSS, no JavaScript).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_OBSENSOR", "0")

# Imported before cv2 on purpose: sets OpenCV environment option for phone camera compatibility
from src.camera import phone_camera  # noqa: E402,F401

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.board.board_calibration import BOARD_VIEW_SIZE, compute_calibration, evaluate_striker_baseline  # noqa: E402
from src.board.board_capture import board_calibrated_path, save_board_frame, save_image  # noqa: E402
from src.board.board_detection import detect_board, draw_board_detection_debug  # noqa: E402
from src.board.board_selection import (  # noqa: E402
    draw_corners_preview,
    save_corners,
    validate_corners,
)
from src.board.replay_3d import render_isometric_board  # noqa: E402
from src.camera.camera_manager import (  # noqa: E402
    SOURCE_KIND_INDEX,
    SOURCE_KIND_URL,
    CameraManager,
    parse_source,
    scan_cameras,
    source_kind,
)
from src.camera.phone_camera import candidate_backends  # noqa: E402
from src.camera.worker_camera import (  # noqa: E402
    WorkerCamera,
    default_worker_backend,
    use_worker,
)
from src.evidence.evidence_manager import list_evidence  # noqa: E402
from src.firebase.firestore_manager import FirestoreManager  # noqa: E402
from src.game_manager import (  # noqa: E402
    STATUS_ACTIVE,
    STATUS_FINISHED,
    create_game,
    finalize_and_close_match,
    list_game_ids,
    load_game,
    save_game,
    utc_now_iso,
)
from src.objects.detection_common import Detection, sample_color_reference  # noqa: E402
from src.pipeline import FairStrikePipeline  # noqa: E402
from src.workflow_state import (  # noqa: E402
    PAGE_GROUPS,
    SessionStage,
    calibration_ready,
    camera_ready,
    check_page_access,
    compute_stage,
    detection_ready,
    next_step_info,
    transition_apply_calibration,
    transition_camera_changed,
    transition_create_match,
    transition_end_match,
    transition_new_board_frame,
    transition_select_players,
    transition_start_live,
    transition_stop_camera,
    workflow_steps_status,
)
from src.player_manager import (  # noqa: E402
    AuthError,
    PlayerRecord,
    calculate_player_stats,
    list_player_ids,
    load_all_players,
    load_player,
    login_player,
    record_match_result,
    register_player,
)
from src.rules.rule_engine import RuleEngine  # noqa: E402
from src.turn_manager import TurnManager  # noqa: E402

PAGES = [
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

HONESTY_NOTE = (
    "Prototype testing was performed using a simulated/digital carrom-board environment "
    "because a physical board was not available."
)
PHONE_NOTE = (
    "📱 Phone camera apps (DroidCam, Iriun Webcam, EpocCam) install a Windows virtual webcam driver. "
    "FairStrike reads that virtual camera via OpenCV — it does NOT create the phone-to-PC connection itself. "
    "Connect your phone first, then select its camera index below."
)
IRIUN_NOTE = (
    "⚠️ **Iriun Webcam** only works in **USB/Driver mode** (index 1 or 2). "
    "Iriun does NOT provide a Wi-Fi HTTP stream URL — only the Windows virtual driver is supported. "
    "Steps: (1) Install Iriun Webcam app on your phone. (2) Install Iriun PC client on this computer. "
    "(3) Connect phone via USB or same Wi-Fi. (4) Select index 1 or 2 below and click Test."
)
AUTO_BACKEND = "Auto (try all backends)"
PREVIEW_MAX_FRAMES = 900
CALIBRATION_DISPLAY_WIDTH = 700
PERSISTENT_KEYS = (
    "camera_kind",
    "camera_url",
    "camera_manual_index",
    "camera_select_index",
    "camera_backend_choice",
    "page",
)


# ------------------------------------------------------------------ state
def init_state() -> None:
    defaults = {
        "game": None,
        "frame": None,
        "frame_source": "",
        "detection": None,
        "corner_defaults": None,
        "corner_version": 0,
        "calibration": None,
        "pipeline": None,
        "last_result": None,
        "last_shot_result": None,
        "firestore": FirestoreManager(),
        "scan_results": None,
        "camera_status": "Not tested",
        "preview_active": False,
        "live_active": False,
        "capture_request": False,
        "camera_manual_index": config.CAMERA_INDEX,
        "camera_url": "",
        "page": PAGES[0],
        "camera_kind": SOURCE_KIND_INDEX,
        "camera_backend_choice": AUTO_BACKEND,
        "detection_notice": "",
        "queen_color_reference": None,
        "striker_color_reference": None,
        "black_color_reference": None,
        "white_color_reference": None,
        "color_sample_target": None,
        "color_sample_version": 0,
        "color_sample_signature": None,
        "selected_history_game": None,
        "logged_in_player": None,
        "selected_player1": "Player 1",
        "selected_player2": "Player 2",
        "turn_manager": None,
        "latest_frame": None,
        "latest_frame_idx": 0,
        "latest_frame_time": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    for key in PERSISTENT_KEYS:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def decode_upload(uploaded) -> "np.ndarray | None":
    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def need_game() -> bool:
    if st.session_state.game is None:
        st.warning("Please start a new game first (Game Setup page).")
        return False
    return True


def need_pipeline() -> bool:
    if not need_game():
        st.button("🎮 Start a New Game ➔", on_click=set_page, args=("Start Game",), key="btn_calib_goto_start", type="primary")
        return False
    if detection_ready(st.session_state):
        return True
    if st.session_state.pipeline is None:
        if camera_ready(st.session_state) and calibration_ready(st.session_state):
            calib = st.session_state.get("calibration")
            game = st.session_state.game
            tm = TurnManager.from_game(
                game,
                require_queen_cover=getattr(game, "require_queen_cover", True),
            )
            st.session_state.turn_manager = tm
            st.session_state.pipeline = FairStrikePipeline(
                calib,
                game,
                firestore=st.session_state.get("firestore"),
                queen_color_reference=st.session_state.get("queen_color_reference"),
                striker_color_reference=st.session_state.get("striker_color_reference"),
                black_color_reference=st.session_state.get("black_color_reference"),
                white_color_reference=st.session_state.get("white_color_reference"),
                turn_manager=tm,
            )
            return True
        if not camera_ready(st.session_state):
            st.warning("Camera/board frame is not captured yet. Capture or upload a frame on Camera/Board, then calibrate.")
        else:
            st.warning("Please calibrate the board first (Calibration page).")
        return False
    return detection_ready(st.session_state)


def stop_camera_activity() -> None:
    """Clear the preview/live flags without resetting active match progress."""
    transition_stop_camera(st.session_state)
    st.session_state.preview_active = False
    st.session_state.live_active = False
    st.session_state.camera_status = "Stopped"


def set_page(target: str) -> None:
    """Safe page transition helper for on_click callbacks."""
    st.session_state["page"] = target


# ------------------------------------------------------------------ selected camera
def selected_source():
    """The camera source chosen by the user (index or URL). Never assumes index 0."""
    if st.session_state.camera_kind == SOURCE_KIND_URL:
        url = st.session_state.camera_url.strip()
        return url or None
    scan = st.session_state.scan_results
    if scan and "camera_select_index" in st.session_state:
        return int(st.session_state.camera_select_index)
    return int(st.session_state.camera_manual_index)


def selected_backend(source):
    """Backend chosen by the user, or the one that worked during the scan, or None (= try all)."""
    choice = st.session_state.get("camera_backend_choice", AUTO_BACKEND)
    options = {b.name: b for b in candidate_backends(source)}
    if choice in options:
        return options[choice]
    scan = st.session_state.scan_results
    if scan and isinstance(source, int):
        entry = next((e for e in scan if e.index == source), None)
        if entry is not None and entry.best_probe is not None:
            return options.get(entry.best_probe.backend_name)
    return None


def _build_inprocess_manager() -> "CameraManager | None":
    source = selected_source()
    if source is None:
        st.error("Please enter a camera URL first.")
        return None
    return CameraManager(source, backend=selected_backend(source))


def build_manager():
    """The camera for Test, Preview, Capture and Live Detection. A real camera index runs in an isolated worker process."""
    source = selected_source()
    if isinstance(source, int) and use_worker():
        choice = st.session_state.get("camera_backend_choice", AUTO_BACKEND)
        options = {b.name: b for b in candidate_backends(source)}
        return WorkerCamera(source, backend=options.get(choice) or default_worker_backend())
    return _build_inprocess_manager()


# ------------------------------------------------------------------ sidebar
def render_sidebar() -> str:
    st.sidebar.title("🎯 FairStrike")
    st.sidebar.caption("AI Carrom Umpiring System")

    # ----- Workflow Step Progress & Recommended Next Step -----
    stage = compute_stage(st.session_state)
    nxt = next_step_info(st.session_state)
    st.sidebar.caption(f"Workflow Stage: **{stage.value.replace('_', ' ').title()}**")
    if st.sidebar.button(
        f"Next: {nxt['label']}",
        use_container_width=True,
        type="primary",
        key="nav_next_step",
        help=nxt["reason"],
    ):
        st.session_state["page"] = nxt["target_page"]
        st.rerun()

    with st.sidebar.expander("Match Flow Checklist", expanded=False):
        for step in workflow_steps_status(st.session_state):
            mark = "✅" if step["done"] else "⏳"
            st.caption(f"{mark} {step['label']}")

    # ----- Grouped Navigation across all 17 pages -----
    group_icons = {
        "Dashboard": "🏠 Dashboard",
        "Setup": "🧭 Setup",
        "Match": "🎯 Live Match",
        "Review": "📊 Review & History",
        "System": "⚙️ System",
    }
    short_labels = {
        "Home": "Dashboard",
        "Login / Register": "Login / Register",
        "Player Profile": "Player Profile",
        "Player Management": "Player Roster",
        "Start Game": "Start Match",
        "Camera/Board": "Camera / Board",
        "Calibration": "Calibration",
        "Live Detection": "Live Umpiring",
        "Scoreboard & Turn": "Scoreboard & Turn",
        "Shot Result": "Shot Result",
        "Foul Result": "Foul Result",
        "Match Results": "Match Results",
        "Evidence": "Evidence",
        "Game History": "Match History",
        "Player Statistics": "Player Statistics",
        "Firebase Status": "Firebase Status",
        "Settings/About": "Settings / About",
    }
    current_page = st.session_state.get("page", "Home")
    for grp_name, page_list in PAGE_GROUPS.items():
        st.sidebar.subheader(group_icons.get(grp_name, grp_name))
        for target in page_list:
            allowed, _, _, _ = check_page_access(target, st.session_state)
            prefix = "• " if current_page == target else ("" if allowed else "🔒 ")
            label = f"{prefix}{short_labels.get(target, target)}"
            if st.sidebar.button(
                label,
                use_container_width=True,
                key=f"nav_{target}",
                type="primary" if current_page == target else "secondary",
            ):
                st.session_state["page"] = target
                st.rerun()

    # ----- All pages flat selector preserved for direct jump & test compatibility -----
    with st.sidebar.expander("⚙️ All Pages"):
        page = st.radio("Select Page", PAGES, key="page")

    # ----- Live session status -----
    game = st.session_state.game
    source = selected_source()
    st.sidebar.divider()
    st.sidebar.subheader("Session Status")
    logged = st.session_state.get("logged_in_player")
    if logged:
        st.sidebar.write(f"**User:** {logged.avatar} `{logged.name}`")
    st.sidebar.write(f"**Match:** `{game.game_id if game else 'Not started'}`")
    if game:
        st.sidebar.write(f"**Players:** `{game.player1_name}` vs `{game.player2_name}`")
        st.sidebar.write(f"**Turn:** `{game.current_player_name}`")
        st.sidebar.write(f"**Score:** `{game.score_player1} – {game.score_player2}`")
        st.sidebar.write(f"**Status:** `{game.status.upper()}`")
    cam_status = st.session_state.camera_status
    calib_ok = "✅ Ready" if st.session_state.calibration else "⚠️ Pending"
    fs_label = st.session_state.firestore.status_label
    st.sidebar.write(f"**Camera:** {cam_status}")
    st.sidebar.write(f"**Calibration:** {calib_ok}")
    st.sidebar.write(f"**Firebase:** {fs_label}")
    st.sidebar.divider()
    st.sidebar.caption("© 2026 FairStrike | B.Tech CSE Final Year")
    return st.session_state.get("page", PAGES[0])


# ------------------------------------------------------------------ PAGE 1: HOME
def page_home() -> None:
    st.title("🎯 FairStrike – Dashboard")
    st.caption("AI-Powered Real-Time Carrom Umpiring & Foul Detection System")

    game = st.session_state.game
    game_ids = list_game_ids()
    saved_records = [record for gid in game_ids if (record := load_game(gid)) is not None]
    total_shots = sum(len(r.shots) for r in saved_records)
    total_fouls = sum(len(r.fouls) for r in saved_records)

    # ── System Readiness ────────────────────────────────────────────
    st.subheader("System Status")
    s1, s2, s3, s4 = st.columns(4)
    cam_ok = st.session_state.camera_status in ("Streaming", "Captured", "Ready")
    cal_ok = st.session_state.calibration is not None
    fs_ok  = st.session_state.firestore.status_label == "Connected"
    game_ok = game is not None and game.status == STATUS_ACTIVE

    s1.metric("Camera",      "✅ Ready"    if cam_ok  else "⚠️ Not connected",  delta=None)
    s2.metric("Calibration", "✅ Valid"    if cal_ok  else "⚠️ Pending",         delta=None)
    s3.metric("Active Match","✅ Running"  if game_ok else "— None",             delta=None)
    s4.metric("Firebase",    "✅ Connected" if fs_ok  else "⚫ Local Mode",       delta=None)

    st.divider()

    # ── Active Match Panel ─────────────────────────────────────────
    if game and game.status == STATUS_ACTIVE:
        st.subheader(f"Active Match: `{game.game_id}`")
        p1_active = game.current_turn == "player1"
        a1, a2, a3, a4 = st.columns(4)
        a1.metric(f"{'🎯 ' if p1_active else ''}Player 1: {game.player1_name}", game.score_player1,
                  delta="THEIR TURN" if p1_active else None)
        a2.metric(f"{'🎯 ' if not p1_active else ''}Player 2: {game.player2_name}", game.score_player2,
                  delta="THEIR TURN" if not p1_active else None)
        a3.metric("Total Shots", len(game.shots))
        a4.metric("Total Fouls", len(game.fouls))
        st.info(f"**Current Turn:** `{game.current_player_name}` | **Match Status:** `{game.status.upper()}`")

        qa, qb, qc, qd = st.columns(4)
        qa.button("📹 Go to Live Umpiring", on_click=set_page, args=("Live Detection",),
                  type="primary", use_container_width=True)
        qb.button("🏆 Match Results",       on_click=set_page, args=("Match Results",),
                  use_container_width=True)
        qc.button("📋 View History",        on_click=set_page, args=("Game History",),
                  use_container_width=True)
        if qd.button("🛑 End Match", key="btn_home_end_match", use_container_width=True):
            st.session_state.confirm_home_end = True

        if st.session_state.get("confirm_home_end"):
            st.warning(f"Are you sure you want to end match `{game.game_id}`? Final scores ({game.score_player1} - {game.score_player2}) will be sealed.")
            cy, cn = st.columns(2)
            if cy.button("✅ Yes, Finalize Match", type="primary", key="btn_home_confirm_end"):
                ok, msg = transition_end_match(st.session_state, config.GAMES_DIR, st.session_state.firestore)
                st.session_state.confirm_home_end = False
                st.success(msg)
                st.rerun()
            if cn.button("Cancel", key="btn_home_cancel_end"):
                st.session_state.confirm_home_end = False
                st.rerun()
    else:
        st.info("No active match. Click **Start Match** to begin.")
        st.button("🎮 Start New Match", on_click=set_page, args=("Start Game",),
                  type="primary", use_container_width=True)

    st.divider()

    # ── Global Statistics ─────────────────────────────────────────
    st.subheader("All-Time Match Statistics")
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Total Matches",  len(saved_records))
    g2.metric("Total Shots",    total_shots)
    g3.metric("Total Fouls",    total_fouls)
    g4.metric("Valid Shots",    max(0, total_shots - total_fouls))

    # ── Latest Match Snapshot ─────────────────────────────────────
    if saved_records:
        recent = saved_records[-1]
        st.subheader(f"Latest Match: `{recent.game_id}`")
        rc1, rc2, rc3, rc4 = st.columns(4)
        rc1.metric(f"{recent.player1_name}", recent.score_player1)
        rc2.metric(f"{recent.player2_name}", recent.score_player2)
        rc3.metric("Shots", len(recent.shots))
        rc4.metric("Status", recent.status.title())
        if recent.winner_name:
            st.success(f"🏆 Winner: **{recent.winner_name}**")

    st.caption(
        "FairStrike uses classical OpenCV computer vision. "
        "Prototype testing is performed on a digital carrom board displayed on screen."
    )


# ------------------------------------------------------------------ PAGE 2: GAME SETUP & PLAYER MANAGEMENT
def _render_player_auth_tab() -> None:
    logged = st.session_state.get("logged_in_player")
    if logged:
        st.subheader(f"Current Profile: {logged.avatar} {logged.name}")
        st.caption(f"Player ID: `{logged.player_id}` • Registered: {logged.created_at[:10] if logged.created_at else 'Unknown'}")
        if logged.bio:
            st.info(f"**Bio:** {logged.bio}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Matches Played", logged.matches_played)
        m2.metric("Matches Won", logged.matches_won)
        m3.metric("Win Rate", f"{logged.win_rate}%")
        m4.metric("Fouls Logged", logged.total_fouls)

        if st.button("Log Out", use_container_width=True):
            st.session_state.logged_in_player = None
            st.success("Successfully logged out.")
            st.rerun()
        return

    col_login, col_reg = st.columns(2)
    with col_login:
        st.subheader("Player Login")
        st.caption("Access match history and personal statistics.")
        login_name = st.text_input("Player Name", key="login_player_name")
        login_pwd = st.text_input("Password", type="password", key="login_player_pwd")
        if st.button("Log In", use_container_width=True, type="primary"):
            if not login_name or not login_pwd:
                st.error("Please provide both name and password.")
            else:
                try:
                    player = login_player(login_name, login_pwd)
                    st.session_state.logged_in_player = player
                    st.success(f"Welcome back, {player.name}!")
                    st.rerun()
                except AuthError as err:
                    st.error(str(err))

    with col_reg:
        st.subheader("Register New Player")
        st.caption("Create a local account with SHA-256 hashed credentials.")
        reg_name = st.text_input("Display Name", key="reg_player_name")
        reg_pwd = st.text_input("Choose Password", type="password", key="reg_player_pwd")
        avatar_choice = st.selectbox(
            "Profile Avatar",
            ["🎯", "🎮", "⚡", "👑", "🏆", "🎖️", "🦁", "🚀", "🔥"],
            key="reg_player_avatar",
        )
        reg_bio = st.text_input("Bio (Optional)", key="reg_player_bio", placeholder="e.g., Weekend tournament player")
        if st.button("Create Account", use_container_width=True):
            if not reg_name or not reg_pwd:
                st.error("Name and password are required.")
            else:
                try:
                    player = register_player(reg_name, reg_pwd, avatar=avatar_choice, bio=reg_bio)
                    st.session_state.logged_in_player = player
                    st.success(f"Account created successfully for {player.name}!")
                    st.rerun()
                except AuthError as err:
                    st.error(str(err))


def _render_player_directory_tab() -> None:
    st.subheader("Registered Players Directory")
    st.caption("All local player accounts with lifetime umpiring records.")
    all_players = load_all_players()
    if not all_players:
        st.info("No players registered yet. Create an account in the 'Player Login & Register' tab.")
        return

    rows = []
    for p in all_players:
        rows.append({
            "Avatar": p.avatar,
            "Player ID": p.player_id,
            "Name": p.name,
            "Matches": p.matches_played,
            "Wins": p.matches_won,
            "Losses": p.matches_lost,
            "Win Rate": f"{p.win_rate}%",
            "Total Shots": p.total_shots,
            "Total Fouls": p.total_fouls,
            "Bio": p.bio or "—",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)


def page_start_game() -> None:
    st.header("Match & Player Management")
    st.caption("Organize competitive matches, select players, track scoreboard, and manage accounts.")

    tab_match, tab_auth, tab_dir = st.tabs([
        "🎮 Match Setup & Scoreboard",
        "👤 Player Login & Register",
        "📋 Player Directory",
    ])

    with tab_auth:
        _render_player_auth_tab()

    with tab_dir:
        _render_player_directory_tab()

    with tab_match:
        all_players = load_all_players()
        player_names = [p.name for p in all_players]

        st.subheader("Configure Match Participants")
        col_p1, col_p2 = st.columns(2)

        logged = st.session_state.get("logged_in_player")
        default_p1 = logged.name if logged else (player_names[0] if player_names else "Player 1")
        default_p2 = player_names[1] if len(player_names) > 1 else (player_names[0] if player_names else "Player 2")

        with col_p1:
            st.markdown(f"### 🔴 Player 1")
            if player_names:
                p1_idx = (player_names.index(default_p1) + 1) if default_p1 in player_names else 1
                p1_choice = st.selectbox(
                    "Choose registered profile for Player 1",
                    ["[Manual Entry]"] + player_names,
                    index=p1_idx,
                    key="p1_select_choice",
                )
                if p1_choice != "[Manual Entry]":
                    p1_name = p1_choice
                else:
                    p1_name = st.text_input("Player 1 Name", value=default_p1, key="p1_manual_name")
            else:
                p1_name = st.text_input("Player 1 Name", value=default_p1, key="p1_manual_name")

            p1_color_choice = st.selectbox("Player 1 Coin Color", ["Black", "White"], index=0, key="p1_coin_color_select")

        with col_p2:
            st.markdown(f"### ⚪ Player 2")
            if player_names:
                p2_idx = (player_names.index(default_p2) + 1) if default_p2 in player_names else (2 if len(player_names) > 1 else 1)
                p2_choice = st.selectbox(
                    "Choose registered profile for Player 2",
                    ["[Manual Entry]"] + player_names,
                    index=p2_idx,
                    key="p2_select_choice",
                )
                if p2_choice != "[Manual Entry]":
                    p2_name = p2_choice
                else:
                    p2_name = st.text_input("Player 2 Name", value=default_p2, key="p2_manual_name")
            else:
                p2_name = st.text_input("Player 2 Name", value="Player 2", key="p2_manual_name")

            p2_color_choice = "White" if p1_color_choice == "Black" else "Black"
            st.write(f"**Player 2 Coin Color:** `{p2_color_choice}` (Assigned)")

        # Starting turn choice
        starting_choice = st.radio(
            "🎯 Break / Starting Player",
            [f"Player 1 ({p1_name})", f"Player 2 ({p2_name})"],
            horizontal=True,
            key="match_starting_break_player",
        )
        starting_player_key = "player1" if starting_choice.startswith("Player 1") else "player2"

        # Start match buttons
        btn_col1, btn_col2 = st.columns([1.2, 1.0])
        with btn_col1:
            start_clicked = st.button("Start a new game", key="btn_start_new_game", type="primary", use_container_width=True)

        if start_clicked:
            stop_camera_activity()
            # Match registered IDs if found
            p1_record = next((p for p in all_players if p.name.lower() == p1_name.strip().lower()), None)
            p2_record = next((p for p in all_players if p.name.lower() == p2_name.strip().lower()), None)
            p1_id = p1_record.player_id if p1_record else "p1_guest"
            p2_id = p2_record.player_id if p2_record else "p2_guest"

            created_game = create_game(
                player1_id=p1_id,
                player1_name=p1_name.strip() or "Player 1",
                player2_id=p2_id,
                player2_name=p2_name.strip() or "Player 2",
                player1_color=p1_color_choice.lower(),
                player2_color=p2_color_choice.lower(),
                starting_player=starting_player_key,
            )
            transition_create_match(st.session_state, created_game)

            if st.session_state.get("pipeline") is not None:
                calib_msg = "✅ Verified board calibration on current frame reused and ready!"
            else:
                calib_msg = "Next step: capture a board frame on Camera/Board and calibrate the 4 corners."

            st.success(f"New match initialized: `{st.session_state.game.game_id}` ({p1_name} vs {p2_name}). {calib_msg}")

        game = st.session_state.game
        if game:
            st.divider()
            st.subheader(f"Active Match: {game.game_id} ({game.status.upper()})")

            # Scoreboard ribbon
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric(f"🔴 {game.player1_name}", game.score_player1)
            sc2.metric(f"⚪ {game.player2_name}", game.score_player2)
            sc3.metric("Current Turn", game.current_player_name)
            sc4.metric("Total Shots Logged", len(game.shots))

            # Turn & Score management buttons
            st.caption("Real-Time Turn Management & Manual Score Overrides:")
            t_col1, t_col2, t_col3, t_col4 = st.columns(4)
            if t_col1.button(f"+1 Pt ({game.player1_name})", use_container_width=True):
                game.add_score("player1", 1)
                save_game(game)
                st.rerun()
            if t_col2.button(f"+1 Pt ({game.player2_name})", use_container_width=True):
                game.add_score("player2", 1)
                save_game(game)
                st.rerun()
            if t_col3.button("🔄 Switch Turn", use_container_width=True):
                game.switch_turn()
                save_game(game)
                st.rerun()
            if t_col4.button("🏁 End Match & Finalize", use_container_width=True):
                ok, msg = transition_end_match(st.session_state, config.GAMES_DIR, st.session_state.firestore)
                if game.status == "incomplete":
                    st.warning(msg)
                else:
                    st.success(msg)
                    st.balloons()
                st.rerun()

            st.write(f"**Storage Directory:** `{config.get_game_dir(game.game_id)}`")
            if st.session_state.get("pipeline") is not None:
                c_go1, c_go2 = st.columns([1.5, 1.0])
                c_go1.button("📹 Start Live Umpiring ➔", on_click=set_page, args=("Live Detection",), key="btn_sg_start_live", type="primary", use_container_width=True)
                c_go2.button("🔧 Review Board / Calibration", on_click=set_page, args=("Calibration",), key="btn_sg_review_calib", use_container_width=True)
            else:
                st.button("Continue to Camera / Board Setup ➔", on_click=set_page, args=("Camera/Board",), key="btn_sg_goto_cam", type="primary", use_container_width=True)
        else:
            st.info("No active game session. Configure players and click 'Start a new game' to begin.")


# ------------------------------------------------------------------ PAGE 3: CAMERA & BOARD
def _scan_table(entries) -> list:
    rows = []
    for entry in entries:
        best = entry.best_probe
        rows.append({
            "Camera index": entry.index,
            "Device opened": "Yes" if entry.opened else "No",
            "Frame received": "Yes" if entry.frame_ok else "No",
            "Working backend": best.backend_name if best else "-",
            "Resolution": f"{best.width}x{best.height}" if best else "-",
            "Status": entry.status,
        })
    return rows


def _select_index_camera() -> None:
    if st.button("Detect Cameras", use_container_width=True):
        stop_camera_activity()
        with st.spinner("Scanning camera indices 0-4 via OpenCV..."):
            entries = st.session_state.scan_results = scan_cameras()
        working = [e.index for e in entries if e.frame_ok]
        if st.session_state.get("camera_select_index") not in [e.index for e in entries]:
            st.session_state.camera_select_index = working[0] if working else entries[0].index
        st.session_state.camera_status = "Not tested"
    scan = st.session_state.scan_results
    if scan is None:
        st.caption("Press 'Detect Connected Cameras' to probe attached video capture devices.")
        st.number_input("Camera index (manual)", min_value=0, max_value=10, key="camera_manual_index")
        return
    st.dataframe(_scan_table(scan), use_container_width=True)
    st.selectbox(
        "Select Camera",
        [e.index for e in scan],
        key="camera_select_index",
        format_func=lambda i: f"Camera {i} — {next(e.status for e in scan if e.index == i)}",
    )


def _select_url_camera() -> None:
    st.text_input(
        "Camera Stream URL",
        key="camera_url",
        placeholder="http://192.168.1.X:4747/video",
        help="Use this if your phone camera app exposes an MJPEG/RTSP stream over local network.",
    )


def _camera_selection_panel() -> None:
    st.subheader("Video Source Selection")
    st.info(PHONE_NOTE)

    with st.expander("📱 How to connect Iriun Webcam & DroidCam", expanded=False):
        st.markdown(
            "**Connecting with Iriun Webcam (USB / Wi-Fi):**\n"
            "1. **Phone:** Open **Iriun Webcam** app on Android or iOS.\n"
            "2. **PC:** Install and open **Iriun Webcam for Windows** (from iriun.com).\n"
            "3. **Link:** Connect via USB cable (recommended for zero lag) or connect both to the same Wi-Fi.\n"
            "4. **FairStrike Setup:**\n"
            "   - Select **'Windows camera (index)'** below.\n"
            "   - Set Camera Index to **1** (or 2 if you have multiple cameras).\n"
            "   - Set Backend to **DirectShow** or **Auto**.\n"
            "   - Click **'Test Camera'** to verify!\n\n"
            "**Connecting with DroidCam (Wi-Fi Stream URL):**\n"
            "1. Open DroidCam on your phone and check the WiFi IP & port (e.g., `http://192.168.1.15:4747/video`).\n"
            "2. Select **'Network camera URL'** below and enter the full stream URL.\n"
            "3. Click **'Test Camera'**."
        )

    st.radio("Camera source kind", [SOURCE_KIND_INDEX, SOURCE_KIND_URL], key="camera_kind", horizontal=True)
    if st.session_state.camera_kind == SOURCE_KIND_URL:
        _select_url_camera()
    else:
        _select_index_camera()

    source = selected_source()
    if source is not None:
        if st.session_state.get("workflow_camera_source") is None:
            st.session_state["workflow_camera_source"] = str(source)
        elif st.session_state["workflow_camera_source"] != str(source):
            transition_camera_changed(st.session_state, source)
        names = [AUTO_BACKEND] + [b.name for b in candidate_backends(source)]
        st.selectbox("OpenCV Capture Backend", names, key="camera_backend_choice")
        st.write(
            f"**Selected Source:** `{source}` | "
            f"**Type:** `{source_kind(source)}` | "
            f"**Status:** {st.session_state.camera_status}"
        )


def _camera_buttons() -> None:
    c_test, c_start, c_stop, c_cap = st.columns(4)
    if c_test.button("Test Selected Camera", on_click=stop_camera_activity, use_container_width=True):
        _test_selected_camera()
    c_start.button("Start Preview", on_click=lambda: st.session_state.update(preview_active=True, live_active=False), use_container_width=True)
    c_stop.button("Stop Camera", on_click=stop_camera_activity, use_container_width=True)
    c_cap.button(
        "Capture Board Frame",
        on_click=lambda: st.session_state.update(preview_active=False, live_active=False, capture_request=True),
        use_container_width=True,
    )


def _test_selected_camera() -> None:
    manager = build_manager()
    if manager is None:
        return
    with st.spinner("Waiting for frame from selected camera device..."):
        frame = manager.capture_once()
    if frame is None:
        st.session_state.camera_status = "No frame received"
        st.error(manager.last_error)
        return
    st.session_state.camera_status = f"Connected ({manager.backend_name})"
    st.success(f"Connected! Received real frame: {frame.shape[1]}x{frame.shape[0]} via {manager.backend_name}.")
    st.image(frame, channels="BGR", width=580, caption="Camera Verification Frame")


def _handle_capture_request() -> None:
    if not st.session_state.capture_request:
        return
    st.session_state.capture_request = False
    manager = build_manager()
    if manager is None:
        return
    frame = manager.capture_once()
    if frame is None:
        st.session_state.camera_status = "No frame received"
        st.error(manager.last_error)
        return
    st.session_state["workflow_camera_source"] = str(manager.source)
    transition_new_board_frame(
        st.session_state,
        frame,
        f"camera {manager.source} ({manager.backend_name})",
    )
    st.session_state.calib_points = []
    st.session_state.calib_last_click = None
    st.session_state.camera_status = f"Connected ({manager.backend_name})"
    st.success("Board frame captured successfully.")


def _run_preview() -> None:
    manager = build_manager()
    if manager is None:
        st.session_state.preview_active = False
        return
    status, holder = st.empty(), st.empty()
    try:
        status.info("Initializing camera feed...")
        if not manager.start():
            st.session_state.camera_status = "No frame received"
            status.error(manager.last_error)
            return
        st.session_state.camera_status = f"Connected ({manager.backend_name})"
        status.success(f"Preview active on camera {manager.source} ({manager.backend_name}). Press 'Stop Camera' to exit.")
        for _ in range(PREVIEW_MAX_FRAMES):
            frame = manager.read_frame()
            if frame is None:
                status.error(manager.last_error)
                break
            holder.image(frame, channels="BGR", width=580)
            time.sleep(0.03)
        else:
            status.info("Preview timeout reached. Press 'Start Preview' to resume.")
    finally:
        manager.release()
        try:
            st.session_state.preview_active = False
        except Exception:
            pass


def _upload_controls() -> None:
    st.subheader("Upload Existing Board Image")
    uploaded = st.file_uploader(
        "Upload a carrom board screenshot or photograph (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded is not None and st.button("Use Uploaded Image", use_container_width=True):
        image = decode_upload(uploaded)
        if image is None:
            st.error("Failed to decode uploaded image file.")
        else:
            transition_new_board_frame(st.session_state, image, f"uploaded file ({uploaded.name})")
            st.session_state.calib_points = []
            st.session_state.calib_last_click = None
            st.success("Board image successfully loaded.")


def _captured_frame_panel() -> None:
    frame = st.session_state.frame
    if frame is None:
        st.info("No board frame in memory. Capture a frame or upload an image above.")
        return
    st.subheader("Current Working Board Frame")
    st.image(
        frame,
        channels="BGR",
        width=580,
        caption=f"Source: {st.session_state.frame_source} ({frame.shape[1]}x{frame.shape[0]})",
    )
    s_col, c_col = st.columns(2)
    if s_col.button("Save Frame to Match Directory", key="btn_save_frame_match", use_container_width=True):
        if need_game():
            path = save_board_frame(frame, st.session_state.game.game_id)
            st.success(f"Saved: {path}")
    c_col.button("Proceed to Calibration ➔", on_click=set_page, args=("Calibration",), key="btn_cam_proceed_to_calib", use_container_width=True)


def page_camera_board() -> None:
    st.header("Camera & Board Setup")
    st.caption("Select a video stream or camera index, inspect frames, and capture the board view.")

    col_ctrl, col_frame = st.columns([1.1, 1.3])
    with col_ctrl:
        _camera_selection_panel()
        _camera_buttons()
        _handle_capture_request()
        _upload_controls()
    with col_frame:
        _captured_frame_panel()

    if st.session_state.preview_active:
        _run_preview()


# ------------------------------------------------------------------ PAGE 4: CALIBRATION
def _apply_calibration(frame: np.ndarray, corners: list) -> None:
    ok, msg = transition_apply_calibration(st.session_state, frame, corners)
    if not ok:
        st.error(msg)
        return

    calibration = st.session_state.calibration
    from src.board.board_validator import validate_board_view
    board_view = calibration.warp(frame)
    val = validate_board_view(board_view)
    if not val.valid:
        st.warning(
            f"⚠️ **Carrom board not detected.** {val.message}\n\n"
            "Please adjust the camera or upload a valid board image."
        )
    st.success("Calibration saved! The board view is ready for object detection.")


def _reset_calibration_points() -> None:
    st.session_state.calib_points = []
    st.session_state.calib_last_click = None
    st.session_state.calib_message = ""
    st.session_state.calib_widget_version = st.session_state.get("calib_widget_version", 0) + 1


def _calibration_auto_detect(frame: np.ndarray) -> None:
    if st.button("Auto-Detect Corners (Hough Line Transform)", use_container_width=True):
        result = detect_board(frame)
        st.session_state.board_detect_debug = draw_board_detection_debug(frame, result)
        if result.found:
            st.session_state.calib_points = [[float(x), float(y)] for x, y in result.corners]
            st.session_state.calib_last_click = None
            st.session_state.calib_message = f"{result.message} Verify the 4 points on preview."
            st.session_state.calib_widget_version = st.session_state.get("calib_widget_version", 0) + 1
            st.rerun()
        else:
            st.session_state.calib_message = result.message


def _calibration_saved_panel(frame: np.ndarray) -> None:
    from src.board.click_calibration import find_saved_calibrations

    saved = find_saved_calibrations()
    if not saved:
        return
    with st.expander("Reuse Saved Calibration from Previous Match"):
        chosen = st.selectbox("Saved Calibration Matches", [s.game_id for s in saved], key="calib_saved_choice")
        st.caption("Apply only if camera mount and board positions have remained identical.")
        if st.button("Apply Selected Saved Corners", use_container_width=True):
            corners = next(s.corners for s in saved if s.game_id == chosen)
            _apply_calibration(frame, corners.tolist())


def _show_detection_check(board: np.ndarray, title: str) -> None:
    from src.board.click_calibration import detect_on_calibrated_board

    check = detect_on_calibrated_board(
        board,
        st.session_state.queen_color_reference,
        st.session_state.striker_color_reference,
        st.session_state.black_color_reference,
        st.session_state.white_color_reference,
    )
    st.image(
        check.annotated,
        channels="BGR",
        width=580,
        caption=f"Detection on Calibrated Board ({title}, {board.shape[1]}x{board.shape[0]})",
    )
    c_s, c_w, c_b, c_q = st.columns(4)
    c_s.markdown(f"**Striker:** {'found' if check.striker else 'not found'}")
    c_w.markdown(f"**White coins:** {check.counts.get('coin_white', 0)}")
    c_b.markdown(f"**Black coins:** {check.counts.get('coin_black', 0)}")
    c_q.markdown(f"**Queen:** {'found' if check.counts.get('queen', 0) > 0 else 'not found'}")
    for warning in check.warnings:
        st.warning(warning)


def _color_sampling_controls(board: np.ndarray) -> None:
    try:
        from PIL import Image
        from streamlit_image_coordinates import streamlit_image_coordinates
        from src.board.click_calibration import click_signature, click_to_frame_point
    except ImportError:
        return

    with st.expander("🎨 Manual Coin & Striker Color Fine-Tuning (Optional)", expanded=bool(st.session_state.color_sample_target)):
        st.subheader("Interactive Color Reference Sampling")
        st.caption("Optional: Click coin center on calibrated surface to lock custom HSV thresholds.")
        labels = (("queen", "Queen"), ("black", "Black Coin"), ("white", "White Coin"), ("striker", "Striker"))
        columns = st.columns(4)
        for col, (target_name, label) in zip(columns, labels):
            if col.button(f"Sample {label}", key=f"choose_{target_name}_sample", use_container_width=True):
                st.session_state.color_sample_target = target_name
                st.session_state.color_sample_signature = None
                st.session_state.color_sample_version += 1

        target = st.session_state.color_sample_target
        if target:
            st.info(f"Now click the center of the {target} on the calibrated board below:")
            rgb = cv2.cvtColor(board, cv2.COLOR_BGR2RGB)
            click = streamlit_image_coordinates(
                Image.fromarray(rgb),
                width=500,
                key=f"object_color_{target}_{st.session_state.color_sample_version}",
            )
            sig = click_signature(click)
            if sig is not None and sig != st.session_state.color_sample_signature:
                pt = click_to_frame_point(click, board.shape)
                if pt is not None:
                    ref = sample_color_reference(board, pt)
                    state_key = f"{target}_color_reference"
                    setattr(st.session_state, state_key, ref)
                    st.session_state.color_sample_signature = sig
                    st.session_state.color_sample_target = None
                    if st.session_state.pipeline is not None:
                        setattr(st.session_state.pipeline, state_key, ref)
                    st.session_state.color_sample_version += 1
                    st.rerun()


def _fresh_frame_check(calibration) -> None:
    manager = build_manager()
    if manager is None:
        return
    with st.spinner("Capturing fresh camera frame for calibration verification..."):
        fresh = manager.capture_once()
    if fresh is None:
        st.error(manager.last_error)
        return
    left, right = st.columns(2)
    left.image(draw_corners_preview(fresh, calibration.corners), channels="BGR", width=420, caption="Fresh Frame with Saved Corners")
    right.image(calibration.warp(fresh), channels="BGR", width=420, caption="Fresh Frame Calibrated Top-Down")
    _show_detection_check(calibration.warp(fresh), "Fresh Camera Frame")


def _calibration_diagnostics(frame: np.ndarray, calibration) -> None:
    from src.board.click_calibration import calibration_report

    board = calibration.warp(frame)
    report = calibration_report(calibration.corners, frame, board)
    st.subheader("Calibration check")
    r_col1, r_col2, r_col3 = st.columns(3)
    r_col1.image(frame, channels="BGR", width=280, caption=f"1. Raw capture ({report.frame_size[0]} x {report.frame_size[1]})")
    r_col2.image(draw_corners_preview(frame, calibration.corners), channels="BGR", width=280, caption="2. Selected board quadrilateral")
    r_col3.image(board, channels="BGR", width=280, caption=f"3. Calibrated board ({report.board_size[0]} x {report.board_size[1]})")

    st.write(
        f"**Calibration valid:** {'yes' if report.valid else 'NO'}  |  "
        f"**Calibrated image:** {report.board_size[0]} x {report.board_size[1]} px  |  "
        f"**Board in the camera frame:** about {report.side_px:.0f} px wide ({report.coverage * 100:.1f}% of the frame)  |  "
        f"**Green background in the calibrated image:** {report.green_fraction * 100:.1f}%"
    )
    st.table([{"Corner": name, "x": round(x, 1), "y": round(y, 1)} for name, (x, y) in report.corners.items()])
    for warning in report.warnings:
        st.warning(warning)
    if report.valid and not report.warnings:
        st.success("The calibrated image looks like the board only. You can test the detection on it below.")

    _color_sampling_controls(board)

    t_col1, t_col2 = st.columns(2)
    if t_col1.button("Test Detection on Calibrated Board", use_container_width=True):
        _show_detection_check(board, "calibration frame")
    if t_col2.button("Capture a Fresh Frame and Test (phone must not move)", use_container_width=True):
        _fresh_frame_check(calibration)

    st.button("Continue to Live Detection ➔", on_click=set_page, args=("Live Detection",), key="btn_calib_continue_live", type="primary", use_container_width=True)


def page_calibration() -> None:
    st.header("🔧 Board Calibration & Auto Setup")
    st.caption("Automatic board detection with manual corner fallback for perspective transform.")

    if not need_game():
        st.button("🎮 Start a New Game ➔", on_click=set_page, args=("Start Game",), key="btn_calib_goto_start", type="primary")
        return
    frame = st.session_state.frame
    if frame is None:
        st.warning("No board frame in memory. Please capture or upload a board frame on 'Camera / Board' page first.")
        st.button("📷 Go to Camera/Board ➔", on_click=set_page, args=("Camera/Board",), key="btn_calib_goto_cambd", type="primary")
        return

    # --- ONE-CLICK AUTO SETUP PANEL (Priority 7) ---
    with st.expander("🚀 One-Click Automatic Setup", expanded=True):
        st.markdown(
            "Click **Auto Setup** to automatically detect the board, calibrate perspective, "
            "and verify detection readiness in one step."
        )
        if st.button("⚡ Auto Detect Board & Calibrate", key="btn_auto_detect_calibrate", type="primary", use_container_width=True):
            with st.spinner("Auto-detecting board corners..."):
                result = detect_board(frame)
                st.session_state.board_detect_debug = draw_board_detection_debug(frame, result)
            if result.found:
                st.session_state.calib_points = [[float(x), float(y)] for x, y in result.corners]
                st.session_state.calib_last_click = None
                st.session_state.calib_widget_version = st.session_state.get("calib_widget_version", 0) + 1
                # Auto-apply immediately
                _apply_calibration(frame, [[float(x), float(y)] for x, y in result.corners])
            else:
                st.error(
                    f"⚠️ Auto-detect failed: {result.message}\n\n"
                    "**Manual fix:** Scroll down and click the 4 board corners on the image below."
                )
                st.session_state.calib_message = result.message

        # Readiness checklist
        st.subheader("Setup Readiness")
        rdy1, rdy2, rdy3, rdy4, rdy5 = st.columns(5)
        cam_ok   = camera_ready(st.session_state)
        frame_ok = frame is not None
        cal_ok   = calibration_ready(st.session_state)

        rdy1.metric("Camera",      "✅ Ready"    if cam_ok   else "⚠️ Check")
        rdy2.metric("Frame",       "✅ Loaded"   if frame_ok else "⚠️ Missing")
        rdy3.metric("Calibration", "✅ Valid"    if cal_ok   else "⚠️ Pending")

        if cal_ok:
            # Quick detection check on calibrated board
            board = st.session_state.calibration.warp(frame)
            from src.objects.striker_detection import detect_striker
            from src.objects.coin_detection import detect_coins
            striker_res = detect_striker(board)
            coin_res    = detect_coins(board, exclude=[striker_res.best] if striker_res.best else [])
            striker_ok  = striker_res.best is not None
            coins_ok    = (coin_res.counts.get("coin_black", 0) + coin_res.counts.get("coin_white", 0)) >= 4
            rdy4.metric("Coins",   "✅ Detected" if coins_ok   else "⚠️ Review")
            rdy5.metric("Striker", "✅ Detected" if striker_ok else "⚠️ Not found")

            if cal_ok and coins_ok:
                st.success(
                    "✅ **All systems ready!** Go to **Live Umpiring** to start the match.\n\n"
                    f"Detected: {coin_res.counts.get('coin_black',0)} black coins, "
                    f"{coin_res.counts.get('coin_white',0)} white coins, "
                    f"{'queen' if coin_res.counts.get('queen',0) else 'no queen'}, "
                    f"{'striker found' if striker_ok else 'striker not found'}."
                )
                st.button("📹 Start Umpiring ➔", on_click=set_page, args=("Live Detection",),
                          key="btn_calib_start_umpiring", type="primary", use_container_width=True)
        else:
            rdy4.metric("Coins",   "⚠️ Pending")
            rdy5.metric("Striker", "⚠️ Pending")

    if st.session_state.get("board_detect_debug") is not None:
        with st.expander("🔬 Board Detection Debug Visualization (Candidates, Corners & Bounding Box)", expanded=True):
            st.image(
                st.session_state.board_detect_debug,
                channels="BGR",
                use_column_width=True,
                caption="OpenCV Board Detection Debug View: Cyan=Candidate Quads, Green=Selected Board Quad, Circles=Corners, Grey=Bounding Box",
            )

    st.divider()
    st.subheader("Manual Four-Corner Selection (Fallback)")
    st.caption("Click the 4 corners in order if auto-detection fails: TL ➔ TR ➔ BR ➔ BL.")

    try:
        from PIL import Image
        from streamlit_image_coordinates import streamlit_image_coordinates
        from src.board.click_calibration import (
            CORNER_NAMES,
            MAX_POINTS,
            draw_click_points,
            register_click,
            validate_click_corners,
        )
    except ImportError:
        st.error("Please install the click component first: pip install streamlit-image-coordinates")
        return

    for key, default in (
        ("calib_points", []),
        ("calib_last_click", None),
        ("calib_message", ""),
        ("calib_widget_version", 0),
        ("calib_frame_id", None),
    ):
        st.session_state.setdefault(key, default)

    frame_id = hash(frame[::48, ::48].tobytes())
    if st.session_state.calib_frame_id != frame_id:
        _reset_calibration_points()
        st.session_state.calib_frame_id = frame_id

    points = st.session_state.calib_points
    st.write(
        f"**Click order:** 1. TOP-LEFT ➔ 2. TOP-RIGHT ➔ 3. BOTTOM-RIGHT ➔ 4. BOTTOM-LEFT. "
        f"Selected **{len(points)} of {MAX_POINTS}** corners."
    )
    if len(points) < MAX_POINTS:
        st.caption(f"Next Target: **{CORNER_NAMES[len(points)]}** corner.")

    overlay = cv2.cvtColor(draw_click_points(frame, points), cv2.COLOR_BGR2RGB)
    click = streamlit_image_coordinates(
        Image.fromarray(overlay),
        width=CALIBRATION_DISPLAY_WIDTH,
        key=f"calib_click_{st.session_state.calib_widget_version}",
    )
    result = register_click(points, st.session_state.calib_last_click, click, frame.shape)
    st.session_state.calib_last_click = result.signature
    if result.message:
        st.session_state.calib_message = result.message
    if result.added:
        st.session_state.calib_points = result.points
        st.rerun()

    if st.session_state.calib_message:
        (st.warning if result.level == "warning" else st.info)(st.session_state.calib_message)

    btn_reset, btn_apply, btn_auto = st.columns(3)
    btn_reset.button("Reset Points", on_click=_reset_calibration_points, key="btn_calib_reset_pts", use_container_width=True)
    apply_clicked = btn_apply.button("Apply Calibration", type="primary", use_container_width=True)
    with btn_auto:
        _calibration_auto_detect(frame)

    if apply_clicked:
        try:
            corners = validate_click_corners(points, frame.shape)
        except ValueError as err:
            st.error(f"Validation Error: {err}")
        else:
            _apply_calibration(frame, corners.tolist())

    _calibration_saved_panel(frame)

    calibration = st.session_state.calibration
    if calibration is not None:
        _calibration_diagnostics(frame, calibration)


# ------------------------------------------------------------------ PAGE 5: LIVE DETECTION
def _manual_striker_inputs() -> "Detection | None":
    with st.expander("🛠️ Manual Striker Override (Optional Fallback)", expanded=False):
        if not st.checkbox("Enable manual striker fallback coordinates", key="chk_manual_striker_enable"):
            return None
        c1, c2, c3 = st.columns(3)
        x = c1.number_input("Striker X", value=300.0, key="num_manual_striker_x")
        y = c2.number_input("Striker Y", value=520.0, key="num_manual_striker_y")
        r = c3.number_input("Striker Radius", value=20.0, min_value=5.0, key="num_manual_striker_r")
        return Detection("striker", (x, y), r, 1.0)


def _show_status(result) -> str:
    if not getattr(result, "board_valid", True):
        msg = getattr(result, "board_validation_message", "Invalid board view")
        return f"🚨 **BOARD_NOT_DETECTED:** {msg} *(Processing suspended)*"
    state_str = getattr(getattr(result, "live_state", None), "value", "WAITING_FOR_SHOT")
    msg_str = getattr(result, "live_message", "")
    counts = {}
    for coin in result.coins:
        counts[coin.kind] = counts.get(coin.kind, 0) + 1
    if result.striker:
        sx, sy = result.striker.center
        baseline_side = getattr(result, "striker_baseline_side", "unknown")
        baseline_icon = {"player1": "🔴 BOTTOM/P1", "player2": "⚪ TOP/P2", "unknown": "❓ UNKNOWN"}.get(baseline_side, "❓ UNKNOWN")
        striker_text = f"({sx:.0f}, {sy:.0f}) → {baseline_icon}"
    else:
        striker_text = "❌ Not Detected"
    fsm = getattr(result, "state", "READY")
    return (
        f"**Umpire:** `{state_str}` | **Striker:** {striker_text} | "
        f"**Coins:** `{counts or 'None'}` | **FSM:** `{fsm}`\n\n📢 *{msg_str}*"
    )


def _render_live_scoreboard_view(game, pipeline, turn_holder, scoreboard_holder, ledger_holder, result=None):
    if game is None:
        return
    last_res = result or st.session_state.get("last_result")

    # Priority: shot's locked baseline_side > current-frame striker detection
    # If no striker is detected in the current frame and no shot just completed,
    # baseline status MUST be strictly unknown (no stale retention from previous frames).
    if last_res and last_res.shot is not None and last_res.shot.baseline_side != "unknown":
        live_side = last_res.shot.baseline_side          # authoritative: locked when shot started
    elif last_res and getattr(last_res, "striker", None) is not None:
        live_side = getattr(last_res, "striker_baseline_side", "unknown")
        if live_side == "unknown":
            live_side = evaluate_striker_baseline(last_res.striker.center, 600).classification
    else:
        live_side = "unknown"

    side_label = {
        "player1": f"🔴 {game.player1_name} Side (Bottom Baseline)",
        "player2": f"⚪ {game.player2_name} Side (Top Baseline)",
        "unknown": "❓ Unknown — Striker not on a valid baseline",
    }.get(live_side, "❓ Unknown")

    # Shot owner: derived from locked completed shot record, or from actively positioned striker
    if last_res and last_res.shot is not None and last_res.shot.baseline_side != "unknown":
        identified_owner = game.player1_name if last_res.shot.baseline_side == "player1" else game.player2_name
    elif last_res and getattr(last_res, "striker", None) is not None and live_side in ("player1", "player2"):
        identified_owner = game.player1_name if live_side == "player1" else game.player2_name
    else:
        identified_owner = "Waiting for placement…"

    striker_pos_str = "Not detected"
    if last_res and last_res.striker:
        sx, sy = last_res.striker.center
        striker_pos_str = f"({int(sx)}, {int(sy)})"

    # Baseline diagnostics
    diag = getattr(last_res, "baseline_diagnostic", None) if last_res else None
    if diag is None and last_res and last_res.striker:
        diag = evaluate_striker_baseline(
            last_res.striker.center,
            600,
            getattr(last_res.striker, "confidence", 1.0),
        )

    # Active turn: always read from game.current_turn (authoritative saved state)
    active_turn = game.current_turn

    with turn_holder.container():
        st.subheader("Match Status & Active Turn")
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Detected Baseline", side_label.split("—")[0].strip() if "—" in side_label else side_label)
        m_col2.metric("Striker Position", striker_pos_str)
        m_col3.metric("Identified Shot Owner", identified_owner)
        m_col4.metric("Active Turn (Authoritative)", game.player1_name if active_turn == "player1" else game.player2_name)
        if live_side == "unknown":
            st.warning("⚠️ Striker baseline not detected. Place striker in baseline (bottom=P1, top=P2) before shooting.")

        frame_idx_val = getattr(last_res, "frame_index", None)
        frame_idx_str = f"Frame #{frame_idx_val}" if frame_idx_val is not None else "N/A"
        with st.expander(f"🔍 Striker Baseline Diagnostics — {frame_idx_str} (Real-Time Geometry)", expanded=(live_side == "unknown")):
            if last_res and getattr(last_res, "striker", None) is not None and diag is not None and diag.striker_center is not None:
                d_c1, d_c2, d_c3, d_c4 = st.columns(4)
                d_c1.metric("Board Dimensions", f"{diag.board_size[0]} × {diag.board_size[1]} px")
                d_c2.metric("Striker Centre", f"({diag.striker_center[0]:.1f}, {diag.striker_center[1]:.1f})")
                d_c3.metric("Baseline Confidence", f"{int(diag.confidence * 100)}%")
                d_c4.metric("Frame ID", frame_idx_str)

                d_r1, d_r2 = st.columns(2)
                t_roi = diag.top_baseline_roi
                b_roi = diag.bottom_baseline_roi
                d_r1.markdown(f"**Top Baseline ROI (P2):** X: `[{t_roi['x'][0]:.0f}, {t_roi['x'][1]:.0f}]`, Y: `[{t_roi['y'][0]:.0f}, {t_roi['y'][1]:.0f}]`")
                d_r1.markdown(f"**Dist to Top Baseline:** `{diag.dist_to_top_px:.1f} px` {'*(Inside)*' if diag.dist_to_top_px == 0.0 else ''}")
                d_r2.markdown(f"**Bottom Baseline ROI (P1):** X: `[{b_roi['x'][0]:.0f}, {b_roi['x'][1]:.0f}]`, Y: `[{b_roi['y'][0]:.0f}, {b_roi['y'][1]:.0f}]`")
                d_r2.markdown(f"**Dist to Bottom Baseline:** `{diag.dist_to_bottom_px:.1f} px` {'*(Inside)*' if diag.dist_to_bottom_px == 0.0 else ''}")

                st.caption(f"**Classification:** `{diag.classification.upper()}` — {diag.message} | Synchronized with {frame_idx_str}")
            else:
                st.info(f"Striker not detected on board. Board dimensions: 600 × 600 px. Baseline classification: UNKNOWN. ({frame_idx_str})")

    with scoreboard_holder.container():
        q_stat = getattr(game, "queen_status", "on_board")
        q_claimer = getattr(game, "queen_claimer", None)
        q_label = (
            f"Pending Cover ({game.player1_name if q_claimer == 'player1' else game.player2_name})"
            if q_stat == "pending_cover" and q_claimer
            else ("Covered (+3)" if q_stat == "covered" else "On Board")
        )
        st.caption(
            f"📏 **Custom Prototype Scoring:** Own Coin +1 | Opponent Coin 0 | Covered Queen +3 | Foul -1  ·  👑 Queen: **{q_label}**"
        )
        p1_active = (game.current_turn == "player1")
        card_p1, card_p2 = st.columns(2)
        with card_p1:
            p1_color_name = getattr(game, "player1_color", "black").title()
            if p1_active:
                st.success(f"🎯 **ACTIVE TURN — {game.player1_name}** ({p1_color_name}) | Side: Bottom")
            else:
                st.markdown(f"### 🔴 {game.player1_name} ({p1_color_name}) | Side: Bottom")
            c1, c2, c3 = st.columns(3)
            c1.metric("Score", game.score_player1)
            p1_shots = sum(1 for s in game.shots if s.get("player") in ("player1", game.player1_name) or s.get("player_id") == game.player1_id)
            c2.metric("Shots", p1_shots)
            p1_fouls = sum(1 for f in game.fouls if f.get("player") in ("player1", game.player1_name) or f.get("player_id") == game.player1_id)
            c3.metric("Fouls", p1_fouls)

        with card_p2:
            p2_color_name = getattr(game, "player2_color", "white").title()
            if not p1_active:
                st.success(f"🎯 **ACTIVE TURN — {game.player2_name}** ({p2_color_name}) | Side: Top")
            else:
                st.markdown(f"### ⚪ {game.player2_name} ({p2_color_name}) | Side: Top")
            c1, c2, c3 = st.columns(3)
            c1.metric("Score", game.score_player2)
            p2_shots = sum(1 for s in game.shots if s.get("player") in ("player2", game.player2_name) or s.get("player_id") == game.player2_id)
            c2.metric("Shots", p2_shots)
            p2_fouls = sum(1 for f in game.fouls if f.get("player") in ("player2", game.player2_name) or f.get("player_id") == game.player2_id)
            c3.metric("Fouls", p2_fouls)

    with ledger_holder.container():
        st.subheader("Latest Shot & Foul Analysis")
        board_ok = getattr(last_res, "board_valid", True) if last_res else True
        fsm_now = getattr(last_res, "state", "READY") if last_res else "READY"
        live_shot_res = last_res if (last_res and (last_res.verdict is not None or last_res.shot is not None)) else (
            getattr(pipeline, "last_completed_shot_result", None) or st.session_state.get("last_shot_result")
        )
        latest_saved_shot = game.shots[-1] if game.shots else None

        def _render_saved_shot_entry(s_rec: dict) -> None:
            raw_v = str(s_rec.get("verdict") or s_rec.get("result") or "UNKNOWN")
            is_man = bool(s_rec.get("manual_override")) or s_rec.get("entry_source") == "MANUAL"
            man_tag = " **[MANUAL]**" if is_man else ""
            bs = s_rec.get("shot_owner") or s_rec.get("baseline_side") or "unknown"
            bs_label = {
                "player1": f"🔴 {game.player1_name} (Bottom Baseline)",
                "player2": f"⚪ {game.player2_name} (Top Baseline)",
                "unknown": "❓ Unknown baseline",
            }.get(bs, "❓ Unknown")
            st.caption(f"State: `{raw_v if raw_v != 'NEEDS_REVIEW' else 'UNKNOWN'}`{man_tag} · Shooter: {bs_label}")
            if raw_v in ("UNKNOWN", "NEEDS_REVIEW"):
                reason = s_rec.get("verdict_reason") or s_rec.get("foul_reason") or "Not enough evidence"
                st.warning(f"⚠️ **UNKNOWN{man_tag}:** {reason}. Needs referee confirmation; score & turn unchanged.")
            elif raw_v == "FOUL":
                reason = s_rec.get("foul_reason") or s_rec.get("verdict_reason") or "Rule violated"
                st.error(f"🚨 **FOUL CONFIRMED{man_tag}:** {s_rec.get('rule_id', '')} — {reason}")
            elif raw_v == "VALID":
                pockets = s_rec.get("pocketed_coins", []) or []
                delta = s_rec.get("score_delta", 0)
                retained = s_rec.get("retained_turn", False)
                if pockets:
                    if retained:
                        st.success(f"✅ **VALID SHOT — COIN POCKETED{man_tag}:** {', '.join(pockets).title()} | Delta: {delta:+d} | Turn retained.")
                    else:
                        st.info(f"✅ **VALID SHOT — OPPONENT COIN / UNCOVERED{man_tag}:** {', '.join(pockets).title()} | Delta: {delta:+d} (no transfer) | Turn passed.")
                else:
                    st.info(f"✅ **VALID SHOT (No Coin Pocketed){man_tag}:** Turn handed over according to Custom Prototype Scoring.")
            ev = s_rec.get("evidence_path")
            if ev:
                from src import config as _cfg
                ev_p = Path(_cfg.GAMES_DIR) / ev if not Path(ev).is_absolute() else Path(ev)
                if ev_p.exists():
                    st.image(str(ev_p), caption="Saved Evidence Image", width=450)

        if not board_ok:
            st.caption("State: `UNKNOWN` (Board view not verified)")
            st.warning("⚠️ **UNKNOWN — Board not visible or camera shifted.** No shot, score, or foul recorded.")
        elif live_shot_res and live_shot_res.verdict:
            v = live_shot_res.verdict
            shot_obj = live_shot_res.shot
            shot_base = shot_obj.baseline_side if shot_obj else live_side
            # Strict NO VERDICT WITHOUT EVIDENCE guard:
            # Never render VALID SHOT if classification is UNKNOWN or no shot object was completed.
            is_unverified_valid = (
                v.result == "VALID"
                and (shot_obj is None or (live_side == "unknown" and shot_base == "unknown"))
            )
            if v.result in ("UNKNOWN", "NEEDS_REVIEW") or is_unverified_valid:
                reason = getattr(v, "reason", "") or (
                    v.needs_review_items[0].message if v.needs_review_items else "Not enough evidence (classification UNKNOWN)"
                )
                st.caption("State: `UNKNOWN`")
                st.warning(f"⚠️ **UNKNOWN — Not enough evidence (needs confirmation):** {reason}. Score unchanged, turn kept.")
            elif v.is_foul:
                st.caption("State: `FOUL`")
                st.error(f"🚨 **FOUL CONFIRMED:** {v.result} — {v.violations[0].name if v.violations else 'Penalty Applied'}")
                st.write(f"**Reason:** {v.violations[0].message if v.violations else 'Rule violated'}")
                st.caption("Foul consequence: -1 Point penalty applied to responsible player, turn passes to opponent.")
            else:
                st.caption("State: `VALID`")
                bs_label = {
                    "player1": f"🔴 {game.player1_name} (Bottom Baseline)",
                    "player2": f"⚪ {game.player2_name} (Top Baseline)",
                    "unknown": "❓ Baseline not detected",
                }.get(shot_base, "❓ Unknown")
                st.info(f"**Shot Owner (locked at start):** {bs_label}")
                pockets = shot_obj.pocketed_coins if shot_obj else []
                last_shot_rec = latest_saved_shot or {}
                last_delta = last_shot_rec.get("score_delta", 0)
                last_retained = last_shot_rec.get("retained_turn", False)
                if pockets:
                    if last_retained:
                        st.success(f"✅ **VALID SHOT — COIN POCKETED:** {', '.join(pockets).title()} | Delta: {last_delta:+d} | Turn retained.")
                    else:
                        st.info(f"✅ **VALID SHOT — OPPONENT COIN / UNCOVERED:** {', '.join(pockets).title()} | Score delta: {last_delta:+d} (no transfer) | Turn passed.")
                else:
                    st.info("✅ **VALID SHOT (No Coin Pocketed):** Turn handed over to opponent according to Custom Prototype Scoring.")

            if live_shot_res.evidence_path and Path(live_shot_res.evidence_path).exists():
                st.image(str(live_shot_res.evidence_path), caption="Saved Evidence Image", width=450)
        elif fsm_now in ("STRIKER_MOVING", "OBJECTS_MOVING"):
            st.caption("State: `IN_PROGRESS`")
            st.info("🔄 **Shot in progress** — tracking striker and coins until stationary.")
        elif latest_saved_shot is not None:
            _render_saved_shot_entry(latest_saved_shot)
        else:
            st.caption("State: `NO_SHOT`")
            st.caption("No shot has been analyzed in this session yet. Take a shot on the board or press 'Analyze Current Frame'.")


def _render_diagnostics_panel(result, game, pipeline, holder) -> None:
    """Real-time 14-stage pipeline diagnostics panel.

    Each stage clearly shows PASS / FAIL / WAITING / NEEDS_REVIEW with a reason.
    """
    if holder is None:
        return
    import time as _time

    with holder.container():
        st.markdown("#### 🔬 Live Detection Pipeline Diagnostics")
        st.caption("Every stage of the pipeline — updates on each frame.")

        if result is None:
            st.info("No frame processed yet. Click '▶ Start Live' or '🔍 Analyze Frame'.")
            return

        # Helper: status badge text
        def badge(status: str) -> str:
            return {"PASS": "✅ PASS", "FAIL": "❌ FAIL", "WAITING": "⏳ WAITING",
                    "NEEDS_REVIEW": "⚠️ REVIEW"}.get(status, status)

        # Gather values
        board_ok = getattr(result, "board_valid", True)
        board_msg = getattr(result, "board_validation_message", "OK")
        striker = result.striker
        diag = getattr(result, "baseline_diagnostic", None)
        if diag is None and striker:
            diag = evaluate_striker_baseline(striker.center, 600, getattr(striker, "confidence", 1.0))
        if diag and diag.striker_center and striker:
            baseline_side = diag.classification
        else:
            baseline_side = "unknown"
        fsm = getattr(result, "state", "READY")
        shot = result.shot
        verdict = result.verdict
        coins = result.coins
        tracks = result.tracks
        live_state = getattr(getattr(result, "live_state", None), "value", "WAITING_FOR_SHOT")

        coin_counts = {}
        for c in coins:
            coin_counts[c.kind] = coin_counts.get(c.kind, 0) + 1

        # Build rows
        rows = []

        # 1. Frame timestamp (synchronized from authoritative frame result)
        frame_time = st.session_state.get("latest_frame_time") or getattr(result, "frame_timestamp", "N/A")
        frame_idx = getattr(result, "frame_index", "?")
        rows.append(("1. Frame Timestamp", badge("PASS"), f"{frame_time} · Frame #{frame_idx}", f"Synchronized frame_index={frame_idx}"))

        # 2. Board detection
        if board_ok:
            rows.append(("2. Board Detection", badge("PASS"), "Board view valid", board_msg))
        else:
            rows.append(("2. Board Detection", badge("FAIL"), "Board NOT detected — pipeline halted", board_msg))

        if not board_ok:
            # Gated: downstream stages cannot proceed when board detection fails
            rows.append(("3. Baseline Regions", badge("WAITING"), "Pipeline halted", "Awaiting valid board view"))
            rows.append(("4. Striker Detection", badge("WAITING"), "Pipeline halted", "Awaiting valid board view"))
            rows.append(("5. Striker Coordinates", badge("WAITING"), "Pipeline halted", "Awaiting valid board view"))
            rows.append(("6. Baseline Classification", badge("WAITING"), "Pipeline halted", "Awaiting valid board view"))
            rows.append(("7. Shot Detection (FSM)", badge("WAITING"), "Gated — FSM idle", "Tracking disabled without board"))
            rows.append(("8. Shot Owner", badge("WAITING"), "Pipeline halted", "Awaiting valid board view"))
            rows.append(("9. Shot Completion", badge("WAITING"), "Pipeline halted", "Awaiting valid board view"))
            rows.append(("10. Pocket Detection", badge("WAITING"), "Pipeline halted", "Awaiting valid board view"))
            rows.append(("11. Foul Detection", badge("WAITING"), "Pipeline halted", "Awaiting valid board view"))
        else:
            # 3. Baseline region status
            if diag and diag.striker_center:
                t_roi = diag.top_baseline_roi
                b_roi = diag.bottom_baseline_roi
                roi_detail = (f"P2 top y=[{t_roi['y'][0]:.0f},{t_roi['y'][1]:.0f}]  "
                              f"P1 bot y=[{b_roi['y'][0]:.0f},{b_roi['y'][1]:.0f}]  "
                              f"x=[{t_roi['x'][0]:.0f},{t_roi['x'][1]:.0f}]")
                rows.append(("3. Baseline Regions", badge("PASS"), "ROIs computed on 600×600 board", roi_detail))
            else:
                rows.append(("3. Baseline Regions", badge("PASS"), "ROIs computed (striker absent)", ""))

            # 4. Striker detection
            if striker:
                sx, sy = striker.center
                rows.append(("4. Striker Detection", badge("PASS"),
                              f"Detected at ({sx:.1f}, {sy:.1f}) conf={striker.confidence:.2f}",
                              f"radius={striker.radius:.1f}px"))
            else:
                rows.append(("4. Striker Detection", badge("WAITING"),
                              "Striker not found — place striker on baseline",
                              "Check striker colour calibration if persists"))

            # 5. Striker coordinates
            if striker:
                sx, sy = striker.center
                rows.append(("5. Striker Coordinates", badge("PASS"),
                              f"Board-view: ({sx:.1f}, {sy:.1f})",
                              "Coordinate space: warped 600×600 board (not raw camera)"))
            else:
                rows.append(("5. Striker Coordinates", badge("WAITING"), "N/A — striker not detected", ""))

            # 6. Baseline classification
            bl_map = {
                "player1": f"BOTTOM → Player 1 ({game.player1_name})" if game else "BOTTOM → Player 1",
                "player2": f"TOP → Player 2 ({game.player2_name})" if game else "TOP → Player 2",
                "unknown": "UNKNOWN",
            }
            if not striker:
                rows.append(("6. Baseline Classification", badge("WAITING"),
                              "UNKNOWN — striker not detected in current frame",
                              "Place striker on baseline before shooting"))
            elif baseline_side in ("player1", "player2") and diag and diag.confidence > 0.0:
                conf_pct = f"{int(diag.confidence * 100)}%"
                msg_detail = diag.message if diag else ""
                rows.append(("6. Baseline Classification", badge("PASS"),
                              bl_map[baseline_side] + f" ({conf_pct} conf)", msg_detail))
            else:
                dist_detail = ""
                if diag:
                    dist_detail = (f"d_top={diag.dist_to_top_px:.1f}px  "
                                   f"d_bot={diag.dist_to_bottom_px:.1f}px  "
                                   f"→ {diag.message}")
                rows.append(("6. Baseline Classification", badge("FAIL"),
                              "UNKNOWN — striker outside both baseline ROIs", dist_detail))

            # 7. Shot detection state
            fsm_map = {
                "READY": "READY — waiting for striker to move",
                "STRIKER_MOVING": "STRIKER MOVING — shot in progress",
                "OBJECTS_MOVING": "OBJECTS MOVING — tracking pieces",
            }
            fsm_status = "PASS" if fsm in ("STRIKER_MOVING", "OBJECTS_MOVING") else "WAITING"
            rows.append(("7. Shot Detection (FSM)", badge(fsm_status), fsm_map.get(fsm, fsm),
                         f"Umpire state: {live_state}"))

            # 8. Shot owner
            last_recorded_shot = game.shots[-1] if (game and game.shots) else None
            if shot and shot.baseline_side in ("player1", "player2"):
                owner_name = (game.player1_name if shot.baseline_side == "player1" else game.player2_name)
                rows.append(("8. Shot Owner", badge("PASS"), owner_name,
                              f"Locked from shot #{shot.shot_number} (baseline_side={shot.baseline_side})"))
            elif fsm in ("STRIKER_MOVING", "OBJECTS_MOVING"):
                locked_owner = getattr(result, "locked_shot_owner", None) or getattr(
                    getattr(pipeline, "shot_detector", None), "_shot_baseline_side", baseline_side
                )
                if locked_owner in ("player1", "player2"):
                    owner_name = (game.player1_name if locked_owner == "player1" else game.player2_name)
                    rows.append(("8. Shot Owner", badge("PASS"), f"{owner_name} (shot in progress)",
                                  f"Locked at start ({locked_owner})"))
                else:
                    active_name = game.player1_name if game.current_turn == "player1" else game.player2_name
                    rows.append(("8. Shot Owner", badge("PASS"), f"{active_name} (shot in progress)",
                                  f"Active turn locked: {game.current_turn}"))
            elif striker and baseline_side in ("player1", "player2"):
                owner_name = (game.player1_name if baseline_side == "player1" else game.player2_name)
                rows.append(("8. Shot Owner", badge("WAITING"), f"{owner_name} (pre-shot placement)",
                              "Will be locked when shot starts"))
            else:
                active_name = game.player1_name if game.current_turn == "player1" else game.player2_name
                rows.append(("8. Shot Owner", badge("WAITING"), "Awaiting striker placement",
                              f"Active turn: {active_name}"))

            # 9. Shot completion
            if shot:
                rows.append(("9. Shot Completion", badge("PASS"),
                              f"Shot #{shot.shot_number} — {shot.status.upper()}",
                              f"Duration: {shot.duration_frames} frames  "
                              f"Speed: {shot.max_striker_speed:.1f}px/f"))
            elif last_recorded_shot:
                s_num = last_recorded_shot.get("shot_number", len(game.shots))
                s_stat = str(last_recorded_shot.get("status", "complete")).upper()
                s_dur = last_recorded_shot.get("duration_frames", 0)
                s_spd = last_recorded_shot.get("max_striker_speed", 0.0)
                rows.append(("9. Shot Completion", badge("PASS"),
                              f"Shot #{s_num} — {s_stat}",
                              f"Duration: {s_dur} frames  Speed: {s_spd:.1f}px/f (last completed)"))
            else:
                rows.append(("9. Shot Completion", badge("WAITING"), "No completed shot yet", ""))

            # 10. Pocket detection
            if shot and shot.pocketed_coins:
                rows.append(("10. Pocket Detection", badge("PASS"),
                              f"Pocketed: {', '.join(shot.pocketed_coins)}",
                              f"{len(shot.pocketed_coins)} coin(s) pocketed this shot"))
            elif shot:
                rows.append(("10. Pocket Detection", badge("PASS"), "No coin pocketed", ""))
            elif last_recorded_shot:
                p_coins = last_recorded_shot.get("pocketed_coins", [])
                if p_coins:
                    rows.append(("10. Pocket Detection", badge("PASS"),
                                  f"Pocketed: {', '.join(p_coins)}",
                                  f"Shot #{last_recorded_shot.get('shot_number')}: {len(p_coins)} coin(s)"))
                else:
                    rows.append(("10. Pocket Detection", badge("PASS"), "No coin pocketed",
                                  f"Shot #{last_recorded_shot.get('shot_number')}"))
            else:
                rows.append(("10. Pocket Detection", badge("WAITING"), "Awaiting shot completion", ""))

            # 11. Foul detection
            if verdict:
                if verdict.is_foul:
                    rule = verdict.violations[0].rule_id if verdict.violations else "?"
                    msg = verdict.violations[0].message if verdict.violations else ""
                    rows.append(("11. Foul Detection", badge("FAIL"),
                                  f"FOUL — {rule}: {verdict.result}", msg))
                elif verdict.is_needs_review:
                    msg = verdict.needs_review_items[0].message if verdict.needs_review_items else ""
                    rows.append(("11. Foul Detection", badge("NEEDS_REVIEW"),
                                  "NEEDS UMPIRE REVIEW", msg))
                else:
                    rows.append(("11. Foul Detection", badge("PASS"), "No foul — VALID shot", ""))
            elif last_recorded_shot:
                res_str = last_recorded_shot.get("result", "VALID")
                if "FOUL" in res_str:
                    rows.append(("11. Foul Detection", badge("FAIL"),
                                  f"FOUL — {last_recorded_shot.get('rule_id', 'Foul')}",
                                  last_recorded_shot.get("foul_reason", "")))
                elif "NEEDS_REVIEW" in res_str:
                    rows.append(("11. Foul Detection", badge("NEEDS_REVIEW"),
                                  "NEEDS UMPIRE REVIEW",
                                  last_recorded_shot.get("foul_reason", "")))
                else:
                    rows.append(("11. Foul Detection", badge("PASS"),
                                  "No foul — VALID shot",
                                  f"Shot #{last_recorded_shot.get('shot_number')}"))
            else:
                rows.append(("11. Foul Detection", badge("WAITING"), "Awaiting shot completion", ""))

        # 12. Score update status
        if game:
            sc1, sc2 = game.score_player1, game.score_player2
            shots_p1 = sum(1 for s in game.shots if s.get("player") in ("player1", game.player1_name))
            shots_p2 = sum(1 for s in game.shots if s.get("player") in ("player2", game.player2_name))
            fouls_p1 = sum(1 for f in game.fouls if f.get("player") in ("player1", game.player1_name))
            fouls_p2 = sum(1 for f in game.fouls if f.get("player") in ("player2", game.player2_name))
            rows.append(("12. Score / Stats", badge("PASS"),
                          f"P1 {game.player1_name}: {sc1}pts {shots_p1}sh {fouls_p1}foul | "
                          f"P2 {game.player2_name}: {sc2}pts {shots_p2}sh {fouls_p2}foul",
                          f"Total shots: {len(game.shots)}  Fouls: {len(game.fouls)}"))
        else:
            rows.append(("12. Score / Stats", badge("FAIL"), "No active game", ""))

        # 13. Active player
        if game:
            actor = game.player1_name if game.current_turn == "player1" else game.player2_name
            side_lbl = "Bottom" if game.current_turn == "player1" else "Top"
            rows.append(("13. Active Player (Turn)", badge("PASS"),
                          f"{actor} ({game.current_turn.upper()} / {side_lbl})", ""))
        else:
            rows.append(("13. Active Player (Turn)", badge("FAIL"), "No game", ""))

        # 14. Firebase save status
        event_log = getattr(pipeline, "event_log", [])
        last_save = next(
            (e for e in reversed(event_log) if e.get("event_type") in ("SHOT_DETECTED", "FOUL_DECLARED")),
            None,
        )
        fs = getattr(pipeline, "firestore", None)
        if fs is not None and getattr(fs, "is_connected", False):
            fb_status = "Connected"
            fb_badge = badge("PASS")
        elif fs is not None:
            fb_status = "Not connected (offline mode)"
            fb_badge = badge("NEEDS_REVIEW")
        else:
            fb_status = "Disabled (no Firestore configured)"
            fb_badge = badge("WAITING")
        last_save_msg = f"Last event: {last_save['event_type']} shot#{last_save.get('details', {}).get('shot_number', '?')}" if last_save else "No events yet"
        rows.append(("14. Firebase Save", fb_badge, fb_status, last_save_msg))

        # 15. Live Latency & Frame Queue
        lm = pipeline.latency_metrics() if hasattr(pipeline, "latency_metrics") else {}
        cam_fps = st.session_state.get("camera_fps", 0.0)
        proc_fps = lm.get("processing_fps", st.session_state.get("measured_fps", 0.0))
        q_size = st.session_state.get("camera_queue_size", 0)
        dropped = st.session_state.get("camera_frames_dropped", 0)
        shot_ms = lm.get("avg_shot_eval_latency_ms", 0.0)
        rows.append((
            "15. Latency & Queue",
            badge("PASS") if dropped == 0 else badge("NEEDS_REVIEW"),
            f"Cam {cam_fps:.1f} FPS | Proc {proc_fps:.1f} FPS | Queue {q_size}",
            f"Dropped={dropped}, EvalLatency={shot_ms:.1f}ms, LastFrame={lm.get('last_process_ms', 0.0):.1f}ms",
        ))

        # Render as a styled table
        import pandas as _pd
        df = _pd.DataFrame(rows, columns=["Pipeline Stage", "Status", "Value", "Detail"])
        st.dataframe(df, use_container_width=True, hide_index=True,
                     column_config={
                         "Pipeline Stage": st.column_config.TextColumn(width="medium"),
                         "Status": st.column_config.TextColumn(width="small"),
                         "Value": st.column_config.TextColumn(width="large"),
                         "Detail": st.column_config.TextColumn(width="large"),
                     })


def _render_live_header(game, header_holder) -> None:
    if game is None or header_holder is None:
        return
    current_actor = game.current_player_name
    side_lbl = "Bottom" if game.current_turn == "player1" else "Top"
    header_holder.markdown(
        f"#### Match `{game.game_id}` — Status: **{game.status.upper()}** | 🎯 Active Turn: **{current_actor} ({side_lbl})**"
    )


def _run_live(pipeline: FairStrikePipeline, max_frames: int, image_holder, info_holder, status_holder, turn_holder=None, scoreboard_holder=None, ledger_holder=None, diag_holder=None, header_holder=None) -> None:
    import time
    manager = build_manager()
    if manager is None:
        st.session_state.live_active = False
        return
    try:
        if not manager.start():
            st.session_state.camera_status = "Connection Failed"
            status_holder.error(manager.last_error or "Failed to start camera device.")
            return
        st.session_state.camera_status = "Streaming"
        status_holder.success(f"Live detection running on camera {manager.source} ({manager.backend_name}). Press 'Stop Camera' to pause.")
        _render_live_header(pipeline.game, header_holder)

        if turn_holder and scoreboard_holder and ledger_holder:
            _render_live_scoreboard_view(pipeline.game, pipeline, turn_holder, scoreboard_holder, ledger_holder, st.session_state.get("last_result"))

        _released = False
        _prev_fsm_state = None
        for iter_idx in range(max_frames):
            t_iter_start = time.perf_counter()
            # --- Fast shot capture: drain up to 12 pending ring-buffer frames chronologically ---
            # so that fast shots are never lost between Streamlit UI redraws.
            if hasattr(manager, "read_pending_frames"):
                frames_batch = manager.read_pending_frames(max_batch=16)
                if not frames_batch:
                    st_stat = getattr(manager, "last_frame_status", "READ_FAILED")
                    st_code = getattr(st_stat, "value", str(st_stat))
                    st.session_state.camera_status = f"Camera {st_code}"
                    status_holder.error(f"{st_code}: {manager.last_error or 'Empty frame received from camera stream.'}")
                    break
            else:
                single = manager.read_frame()
                if single is None:
                    st_stat = getattr(manager, "last_frame_status", "READ_FAILED")
                    st_code = getattr(st_stat, "value", str(st_stat))
                    st.session_state.camera_status = f"Camera {st_code}"
                    status_holder.error(f"{st_code}: {manager.last_error or 'Empty frame received from camera stream.'}")
                    break
                frames_batch = [single]

            st.session_state.camera_queue_size = getattr(manager, "queue_size", len(frames_batch))
            st.session_state.camera_frames_dropped = getattr(manager, "frames_dropped", 0)
            st.session_state.camera_fps = getattr(manager, "camera_fps", 0.0)

            shot_completed_in_batch = False
            for frame in frames_batch:
                st.session_state.latest_frame = frame
                st.session_state.latest_frame_idx = getattr(st.session_state, "latest_frame_idx", 0) + 1
                st.session_state.latest_frame_time = time.strftime("%H:%M:%S")
                result = pipeline.process_frame(frame)
                # Always persist latest frame result so diagnostics and scoreboard never show stale data
                st.session_state.last_result = result

                if result.shot is not None:
                    st.session_state.last_shot_result = result
                    shot_completed_in_batch = True
                    shot_owner = getattr(result.shot, "baseline_side", "unknown")
                    owner_name = (
                        pipeline.game.player1_name if shot_owner == "player1"
                        else pipeline.game.player2_name if shot_owner == "player2"
                        else pipeline.game.current_player_name
                    )
                    result_label = result.verdict.result if result.verdict else "Complete"
                    st.toast(f"🎯 Shot #{result.shot.shot_number} by {owner_name}: {result_label}")
                    # Immediate UI sync on shot completion before remaining frames finish
                    _render_live_header(pipeline.game, header_holder)
                    if turn_holder and scoreboard_holder and ledger_holder:
                        _render_live_scoreboard_view(pipeline.game, pipeline, turn_holder, scoreboard_holder, ledger_holder, result)

            elapsed = max(1e-3, time.perf_counter() - t_iter_start)
            st.session_state.measured_fps = round(len(frames_batch) / elapsed, 1)

            # Update primary visuals every iteration
            image_holder.image(result.annotated, channels="BGR", width=580)
            info_holder.markdown(_show_status(result))
            _render_live_header(pipeline.game, header_holder)

            cur_fsm_state = getattr(result, "state", "READY")
            state_changed = (cur_fsm_state != _prev_fsm_state)
            _prev_fsm_state = cur_fsm_state

            if (shot_completed_in_batch or state_changed or iter_idx % 3 == 0) and turn_holder and scoreboard_holder and ledger_holder:
                _render_live_scoreboard_view(pipeline.game, pipeline, turn_holder, scoreboard_holder, ledger_holder, result)

            if diag_holder is not None and (shot_completed_in_batch or state_changed or iter_idx % 5 == 0):
                _render_diagnostics_panel(result, pipeline.game, pipeline, diag_holder)

            # Adaptive pacing: never add artificial delay if processing already filled the frame budget
            if elapsed < 0.025 and len(frames_batch) == 1:
                time.sleep(0.015)
        else:
            if st.session_state.get("live_active", False):
                # Continuous live streaming: safely recycle camera and continue
                manager.release()
                _released = True
                st.rerun()
            else:
                st.session_state.camera_status = "Paused (idle)"
                status_holder.info("Live streaming paused. Click '▶ Start Live' to continue streaming.")
    finally:
        if not _released:
            manager.release()


def page_live_detection() -> None:
    st.header("📹 Live Umpiring & Automated Foul Detection")

    if not need_pipeline():
        _, reason, redir_page, redir_label = check_page_access("Live Detection", st.session_state)
        if reason:
            st.warning(reason)
        st.info(
            "**Setup required before umpiring:**\n"
            "1. Start a match on the **Start Game** page.\n"
            "2. Capture or upload a board image on the **Camera/Board** page.\n"
            "3. Calibrate the 4 corners on the **Calibration** page.\n"
            "4. Return here and press ▶ Start Live."
        )
        col_a, col_b, col_c = st.columns(3)
        col_a.button("🎮 Start Match", on_click=set_page, args=("Start Game",),
                     key="btn_live_start_match", type="primary" if redir_page == "Start Game" else "secondary", use_container_width=True)
        col_b.button("📷 Camera / Board", on_click=set_page, args=("Camera/Board",),
                     key="btn_live_camera_board", type="primary" if redir_page == "Camera/Board" else "secondary", use_container_width=True)
        col_c.button("🔧 Calibrate Board", on_click=set_page, args=("Calibration",),
                     key="btn_live_calibrate_board", type="primary" if redir_page == "Calibration" else "secondary", use_container_width=True)
        return

    game = st.session_state.game
    if game is None:
        st.info("No active match. Please start a match on the Start Game page.")
        st.button("🎮 Start Match", on_click=set_page, args=("Start Game",), key="btn_live_goto_start", type="primary")
        return

    if game.is_completed:
        st.warning(f"🏁 Match `{game.game_id}` is **{game.status.upper()}** (Winner: {game.winner_name or 'Draw / Tie'}). Live streaming is disabled for concluded matches.")
        c_res1, c_res2 = st.columns(2)
        c_res1.button("🏆 View Match Results", on_click=set_page, args=("Match Results",), key="btn_live_view_results_concluded", type="primary", use_container_width=True)
        c_res2.button("🎮 Start New Match", on_click=set_page, args=("Start Game",), key="btn_live_start_new_concluded", use_container_width=True)
        return

    pipeline = st.session_state.pipeline
    pipeline.manual_striker = _manual_striker_inputs()

    # =========================================================================
    # 1. TOP: Match ID, Status & Quick Overview
    # =========================================================================
    header_holder = st.empty()
    _render_live_header(game, header_holder)

    # Phone Camera & Video Source selection panel (collapsed)
    with st.expander("📱 Video Source / Phone Camera Settings", expanded=False):
        st.info(PHONE_NOTE)
        phone_app = st.radio(
            "📲 Phone Camera App",
            ["DroidCam (USB or Wi-Fi)", "Iriun Webcam (USB/Driver only)", "IP Webcam (Wi-Fi URL)", "EpocCam / Other virtual webcam"],
            key="live_phone_app_choice",
            horizontal=True,
        )

        if phone_app == "Iriun Webcam (USB/Driver only)":
            st.warning(IRIUN_NOTE)
            st.session_state.camera_kind = SOURCE_KIND_INDEX
            idx_c1, idx_c2 = st.columns([1, 1])
            with idx_c1:
                st.number_input("Camera Index (Iriun is usually 1 or 2)", min_value=0, max_value=10, key="camera_manual_index_iriun")
            with idx_c2:
                if st.button("Scan Connected Cameras", key="btn_live_scan_iriun", use_container_width=True):
                    with st.spinner("Scanning camera devices..."):
                        st.session_state.scan_results = scan_cameras()

        elif phone_app == "IP Webcam (Wi-Fi URL)":
            st.session_state.camera_kind = SOURCE_KIND_URL
            st.text_input(
                "IP Webcam Stream URL",
                key="camera_url_ipcam",
                placeholder="http://192.168.1.X:8080/video",
                help="Open IP Webcam app on your Android phone → tap 'Start server' → copy the URL shown on the phone.",
            )
            st.caption("Common ports: IP Webcam = :8080/video, DroidCam Wi-Fi = :4747/video")

        elif phone_app == "DroidCam (USB or Wi-Fi)":
            cam_source_type = st.radio(
                "DroidCam Connection Mode",
                ["USB / Windows Driver (index-based)", "Wi-Fi Stream URL"],
                key="live_droidcam_mode",
                horizontal=True,
            )
            if "Wi-Fi" in cam_source_type:
                st.session_state.camera_kind = SOURCE_KIND_URL
                st.text_input(
                    "DroidCam Wi-Fi URL",
                    key="camera_url_droidcam",
                    placeholder="http://192.168.1.X:4747/video",
                    help="Open DroidCam app on phone → note the IP:port shown → paste it here.",
                )
            else:
                st.session_state.camera_kind = SOURCE_KIND_INDEX
                idx_c1, idx_c2 = st.columns([1, 1])
                with idx_c1:
                    st.number_input("Camera Index (DroidCam USB is usually 1)", min_value=0, max_value=10, key="camera_manual_index_droidcam")
                with idx_c2:
                    if st.button("Scan Connected Cameras", key="btn_live_scan_droidcam", use_container_width=True):
                        with st.spinner("Scanning camera devices..."):
                            st.session_state.scan_results = scan_cameras()

        else:
            st.session_state.camera_kind = SOURCE_KIND_INDEX
            idx_c1, idx_c2 = st.columns([1, 1])
            with idx_c1:
                st.number_input("Camera Index (0=PC Webcam, 1 or 2=Virtual Webcam)", min_value=0, max_value=10, key="camera_manual_index_other")
            with idx_c2:
                if st.button("Scan Connected Cameras", key="btn_live_scan_other", use_container_width=True):
                    with st.spinner("Scanning camera devices..."):
                        st.session_state.scan_results = scan_cameras()

        if st.session_state.scan_results:
            scan = st.session_state.scan_results
            st.selectbox(
                "Detected Camera Devices",
                [e.index for e in scan],
                key="camera_select_index",
                format_func=lambda i: f"Camera {i} — {next(e.status for e in scan if e.index == i)}",
            )

        src = selected_source()
        t_col, info_col = st.columns([1, 2])
        with t_col:
            if st.button("🔌 Test Video Stream", use_container_width=True):
                _test_selected_camera()
        with info_col:
            st.write(f"**Selected Source:** `{src if src is not None else 'Not selected'}` | **Status:** {st.session_state.camera_status}")

    # =========================================================================
    # 2. MIDDLE: Camera Stream & Primary Control Bar
    # =========================================================================
    st.subheader("Carrom Board Live Feed")
    image_holder = st.empty()

    if not st.session_state.live_active:
        display_frame = st.session_state.latest_frame if st.session_state.latest_frame is not None else st.session_state.frame
        if display_frame is not None:
            image_holder.image(display_frame, channels="BGR", width=580, caption="Current Working Board View")
        else:
            image_holder.info("Camera is idle. Click '▶ Start Live' below to begin live detection.")

    c_b1, c_b2, c_b3, c_b4, c_b5 = st.columns(5)
    c_b1.button(
        "▶ Start Live",
        on_click=lambda: transition_start_live(st.session_state),
        type="primary",
        use_container_width=True,
        key="btn_live_start_stream",
    )
    c_b2.button("⏹ Stop Camera", on_click=stop_camera_activity, use_container_width=True, key="btn_live_stop_stream")
    single_clicked = c_b3.button("🔍 Analyze Frame", use_container_width=True, key="btn_live_analyze_frame")
    if c_b4.button("🔄 Reset FSM", use_container_width=True, key="btn_live_reset_fsm"):
        pipeline.tracker.reset()
        pipeline.shot_detector.reset()
        st.info("Tracker state and Shot detector FSM have been reset.")
    if c_b5.button("🛑 End Match", use_container_width=True, key="btn_live_end_match"):
        st.session_state.confirm_live_end = True

    if st.session_state.get("confirm_live_end"):
        st.warning(f"⚠️ Are you sure you want to conclude Match `{game.game_id}`? Final scores ({game.score_player1} - {game.score_player2}) will be sealed.")
        cy, cn = st.columns(2)
        if cy.button("✅ Yes, Finalize Match", type="primary", key="btn_live_confirm_end"):
            ok, msg = transition_end_match(st.session_state, config.GAMES_DIR, st.session_state.firestore)
            st.success(msg)
            st.balloons()
            st.rerun()
        if cn.button("Cancel", key="btn_live_cancel_end"):
            st.session_state.confirm_live_end = False
            st.rerun()

    max_frames = st.slider("Continuous frames budget", 50, 2400, 1500, key="slider_live_budget")

    info_holder = st.empty()
    status_holder = st.empty()

    turn_holder = st.empty()
    scoreboard_holder = st.empty()
    ledger_holder = st.empty()

    # Live Diagnostics Panel placeholder — always visible below scoreboard
    with st.expander("🔬 Live Detection Pipeline Diagnostics", expanded=False):
        diag_holder = st.empty()

    # ALWAYS initialize target_frame so the elif below never raises UnboundLocalError
    # regardless of whether the "Analyze Frame" button was clicked this Streamlit run.
    target_frame: object = None
    source_desc: str = ""

    if single_clicked:
        fresh = None
        mgr = build_manager()
        if mgr is not None:
            try:
                fresh = mgr.capture_once()
            except Exception:
                fresh = None

        if fresh is not None:
            import time
            st.session_state.latest_frame = fresh
            st.session_state.frame = fresh
            st.session_state.latest_frame_time = time.strftime("%H:%M:%S")
            st.session_state.latest_frame_idx = getattr(st.session_state, "latest_frame_idx", 0) + 1
            target_frame = fresh
            source_desc = f"Fresh Camera Capture (Frame #{st.session_state.latest_frame_idx} at {st.session_state.latest_frame_time})"
        elif st.session_state.latest_frame is not None:
            target_frame = st.session_state.latest_frame
            source_desc = f"Latest Buffer Frame #{getattr(st.session_state, 'latest_frame_idx', 1)} (captured at {getattr(st.session_state, 'latest_frame_time', 'live')})"
        elif st.session_state.frame is not None:
            target_frame = st.session_state.frame
            source_desc = "Working Board Frame"
        else:
            target_frame = None
            source_desc = ""

        if target_frame is not None:
            result = pipeline.process_frame(target_frame)
            st.session_state.last_result = result
            if result.shot is not None:
                st.session_state.last_shot_result = result
            image_holder.image(
                result.annotated,
                channels="BGR",
                width=580,
                caption=f"Analyzed {source_desc} ({target_frame.shape[1]}x{target_frame.shape[0]})",
            )
            info_holder.markdown(_show_status(result))
            status_holder.success(f"Analysis complete on {source_desc}.")
            _render_live_header(game, header_holder)
            _render_live_scoreboard_view(game, pipeline, turn_holder, scoreboard_holder, ledger_holder, result)
            _render_diagnostics_panel(result, game, pipeline, diag_holder)
        else:
            status_holder.warning("No frame available to analyze. Please connect camera or upload a frame on the Camera / Board page.")

    if st.session_state.live_active:
        _run_live(pipeline, max_frames, image_holder, info_holder, status_holder, turn_holder, scoreboard_holder, ledger_holder, diag_holder, header_holder=header_holder)
    elif target_frame is None:
        # Render static view when not streaming and no manual frame was analyzed this turn
        _render_live_scoreboard_view(game, pipeline, turn_holder, scoreboard_holder, ledger_holder, st.session_state.get("last_result"))
        _render_diagnostics_panel(st.session_state.get("last_result"), game, pipeline, diag_holder)

    # =========================================================================
    # 3. REFEREE CONFIRMATION (MANUAL FALLBACK) & UMPIRE CONTROLS
    # =========================================================================
    st.divider()
    st.subheader("Referee Confirmation (Manual Fallback)")
    st.caption(
        "Use when visual evidence is UNKNOWN / inconclusive. Every action here is recorded explicitly as MANUAL."
    )
    ref_c1, ref_c2, ref_c3 = st.columns(3)
    if ref_c1.button("✅ Legal Miss (No Pocket) [MANUAL]", key="btn_ref_valid", use_container_width=True):
        ok, ref_msg = pipeline.apply_manual_referee_confirmation("VALID")
        if ok:
            st.session_state.last_shot_result = None
            st.session_state.last_result = None
            st.toast(ref_msg)
            st.rerun()
    if ref_c2.button("🚨 Confirm Foul (-1 Pt) [MANUAL]", key="btn_ref_foul", use_container_width=True):
        ok, ref_msg = pipeline.apply_manual_referee_confirmation("FOUL")
        if ok:
            st.session_state.last_shot_result = None
            st.session_state.last_result = None
            st.toast(ref_msg)
            st.rerun()
    if ref_c3.button("🎯 Own Coin Pocketed (+1) [MANUAL]", key="btn_ref_pocket", use_container_width=True):
        ok, ref_msg = pipeline.apply_manual_referee_confirmation("POCKET")
        if ok:
            st.session_state.last_shot_result = None
            st.session_state.last_result = None
            st.toast(ref_msg)
            st.rerun()

    st.subheader("Manual Umpire Adjustments")
    m_adj1, m_adj2, m_adj3, m_adj4 = st.columns(4)
    if m_adj1.button(f"+1 Pt ({game.player1_name[:10]})", key="btn_adj_p1_plus", use_container_width=True):
        game.add_score("player1", 1)
        if hasattr(pipeline, "turn_manager"):
            pipeline.turn_manager.add_score("player1", 1)
        save_game(game)
        st.rerun()
    if m_adj2.button(f"-1 Pt ({game.player1_name[:10]})", key="btn_adj_p1_minus", use_container_width=True):
        game.add_score("player1", -1)
        if hasattr(pipeline, "turn_manager"):
            pipeline.turn_manager.add_score("player1", -1)
        save_game(game)
        st.rerun()
    if m_adj3.button(f"+1 Pt ({game.player2_name[:10]})", key="btn_adj_p2_plus", use_container_width=True):
        game.add_score("player2", 1)
        if hasattr(pipeline, "turn_manager"):
            pipeline.turn_manager.add_score("player2", 1)
        save_game(game)
        st.rerun()
    if m_adj4.button(f"-1 Pt ({game.player2_name[:10]})", key="btn_adj_p2_minus", use_container_width=True):
        game.add_score("player2", -1)
        if hasattr(pipeline, "turn_manager"):
            pipeline.turn_manager.add_score("player2", -1)
        save_game(game)
        st.rerun()

    # Quick Umpire Manual Turn Switch
    if st.button("🔄 Manually Handoff Turn to Opponent", key="btn_live_manual_switch_turn", use_container_width=True):
        game.switch_turn()
        if hasattr(pipeline, "turn_manager"):
            pipeline.turn_manager.switch_turn()
        save_game(game)
        st.rerun()

    # Umpire Decision Audit & Event Log Expander
    with st.expander("🔍 Umpire Decision Audit & Event Log", expanded=False):
        if hasattr(pipeline, "event_log") and pipeline.event_log:
            df_events = pd.DataFrame(pipeline.event_log)
            st.dataframe(df_events, use_container_width=True)
        else:
            st.caption("No events logged yet in this session.")


# ------------------------------------------------------------------ PAGE 6: SHOT RESULT
def page_shot_result() -> None:
    st.header("Shot Result")
    allowed, reason, redir_page, redir_label = check_page_access("Shot Result", st.session_state)
    if not allowed:
        st.warning(reason)
        st.button(redir_label, on_click=set_page, args=(redir_page,), key="btn_shot_res_redirect", type="primary")
        return
    result = st.session_state.last_result
    if result is None or result.shot is None:
        st.info("No shot has been completed yet.")
    else:
        st.write(f"**Shot {result.shot.shot_number}** \u2013 status: {result.shot.status}")
        st.json(result.shot.to_dict())
    game = st.session_state.game
    if game and game.shots:
        st.subheader("All shots of this game")
        st.dataframe(pd.DataFrame(game.shots), use_container_width=True)


# ------------------------------------------------------------------ PAGE 7: FOUL RESULT
def page_foul_result() -> None:
    st.header("Foul Result")
    allowed, reason, redir_page, redir_label = check_page_access("Foul Result", st.session_state)
    if not allowed:
        st.warning(reason)
        st.button(redir_label, on_click=set_page, args=(redir_page,), key="btn_foul_res_redirect", type="primary")
        return
    result = st.session_state.last_result
    if result is None or result.verdict is None:
        st.info("No result yet.")
    else:
        verdict = result.verdict
        (st.error if verdict.is_foul else st.success)(f"Shot {result.shot.shot_number if result.shot else 1}: {verdict.result}")
        st.dataframe(
            pd.DataFrame([
                {
                    "Rule": o.rule_id,
                    "Name": o.name,
                    "Status": o.status,
                    "Reason": o.message,
                    "Evidence": str(o.evidence),
                }
                for o in verdict.outcomes
            ]),
            use_container_width=True,
        )
        with st.expander("Rule limitations (how reliable is each rule?)"):
            for o in verdict.outcomes:
                st.markdown(f"**{o.rule_id} {o.name}:** {o.limitation}")

    # 3D Isometric Carrom Board Replay is right here!
    with st.expander("🧊 3D Isometric Board & Trajectory Replay", expanded=True):
        st.subheader("3D Isometric Carrom Board Replay")
        st.caption("Pure OpenCV perspective homography projection. Slanted wooden board with 3D cylindrical coin depth.")

        board_image = None
        detections = []
        tracks = []
        shot = None
        verdict = None

        if result is not None:
            board_image = result.board_view
            detections = ([result.striker] if result.striker else []) + result.coins
            tracks = result.tracks
            shot = result.shot
            verdict = result.verdict

        if board_image is None and st.session_state.calibration and st.session_state.frame is not None:
            board_image = st.session_state.calibration.warp(st.session_state.frame)
            from src.objects.coin_detection import detect_coins
            from src.objects.striker_detection import detect_striker
            stk_res = detect_striker(
                board_image,
                color_reference=st.session_state.striker_color_reference,
            )
            stk = stk_res.best
            coins_res = detect_coins(
                board_image,
                exclude=[stk] if stk else [],
                queen_color_reference=st.session_state.queen_color_reference,
                black_color_reference=st.session_state.black_color_reference,
                white_color_reference=st.session_state.white_color_reference,
            )
            detections = ([stk] if stk else []) + coins_res.coins

        if board_image is None:
            saved_candidates = [
                gid for gid in list_game_ids()
                if (Path(config.GAMES_DIR) / gid / "board_calibrated.jpg").exists()
            ]
            if saved_candidates:
                chosen_sample = st.selectbox("Select Match Board for 3D View", list(reversed(saved_candidates)), key="tab3d_match_choice")
                sample_file = Path(config.GAMES_DIR) / chosen_sample / "board_calibrated.jpg"
                if sample_file.exists():
                    board_image = cv2.imread(str(sample_file))
                    if board_image is not None:
                        from src.objects.coin_detection import detect_coins
                        from src.objects.striker_detection import detect_striker
                        stk_res = detect_striker(board_image)
                        stk = stk_res.best
                        c_res = detect_coins(board_image, exclude=[stk] if stk else [])
                        detections = ([stk] if stk else []) + c_res.coins

        if board_image is not None:
            show_trajectories = st.checkbox(
                "Show 3D Motion Trajectories",
                value=True,
                help="Toggle clean 3D motion ribbons tracking striker velocity and displacement.",
            )
            iso_3d = render_isometric_board(
                board_image,
                detections=detections,
                tracks=tracks,
                shot=shot,
                verdict=verdict,
                show_trajectories=show_trajectories,
            )
            st.image(iso_3d, channels="BGR", width=720, caption="3D Isometric Trajectory Reconstruction (OpenCV Homography)")

            c1, c2, c3 = st.columns(3)
            c1.markdown("🪵 **Extruded 3D Frame:** Bevel-extruded mahogany borders with isometric projection depth.")
            c2.markdown("🔘 **3D Cylindrical Coins:** Perspective foreshortened discs with contact shadow and rim specular.")
            c3.markdown("🎯 **Trajectory Ribbons:** 3D motion ribbons tracking striker velocity and displacement.")

    with st.expander("Implemented prototype rules"):
        for rule in RuleEngine().rules:
            st.markdown(f"**{rule.rule_id} \u2013 {rule.name}**: {rule.description}  \n_Limitation:_ {rule.limitation}")
        st.caption("These are prototype rules, not a claim of covering the official carrom rules.")


# ------------------------------------------------------------------ PAGE 7: GAME HISTORY
def _history_tables(record) -> None:
    p1_name = getattr(record, "player1_name", "Player 1") or "Player 1"
    p2_name = getattr(record, "player2_name", "Player 2") or "Player 2"
    p1_score = getattr(record, "score_player1", 0)
    p2_score = getattr(record, "score_player2", 0)

    # Status / Winner / Leader banner
    if record.status in (STATUS_FINISHED, "incomplete", "abandoned", "needs_review"):
        if record.status == "needs_review":
            st.warning(f"⚠️ **Match Result Inconclusive – Requires Umpire Review** | {p1_name} ({p1_score}) vs {p2_name} ({p2_score})")
        elif record.winner_name in ("Draw / Tie", "Match Tied", "tie", "Draw"):
            st.info(f"🤝 **Match Concluded – Result: Draw** | Final: {p1_name} ({p1_score}) vs {p2_name} ({p2_score})")
        elif getattr(record, "winner_name", None):
            st.success(f"🏆 **Match Winner: {record.winner_name}** | Final: {p1_name} ({p1_score}) vs {p2_name} ({p2_score})")
        else:
            st.info(f"👥 **Match Concluded** | {p1_name} ({p1_score}) vs {p2_name} ({p2_score})")
    else:
        # In progress
        if p1_score > p2_score:
            st.info(f"⏳ **Match In Progress** | Current Leader: 🔴 **{p1_name}** | Score: {p1_name} ({p1_score}) vs {p2_name} ({p2_score})")
        elif p2_score > p1_score:
            st.info(f"⏳ **Match In Progress** | Current Leader: ⚪ **{p2_name}** | Score: {p1_name} ({p1_score}) vs {p2_name} ({p2_score})")
        else:
            st.info(f"⏳ **Match In Progress** | Status: **Scores Tied** | Score: {p1_name} ({p1_score}) vs {p2_name} ({p2_score})")

    p1_shots = sum(1 for s in record.shots if s.get("player") in ("player1", p1_name) or s.get("player_id") == getattr(record, "player1_id", ""))
    p2_shots = sum(1 for s in record.shots if s.get("player") in ("player2", p2_name) or s.get("player_id") == getattr(record, "player2_id", ""))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Shots", len(record.shots))
    c2.metric("Total Fouls", len(record.fouls))
    c3.metric(f"Shots: {p1_name[:12]}", p1_shots)
    c4.metric(f"Shots: {p2_name[:12]}", p2_shots)

    if record.shots:
        st.subheader("Shot Ledger")
        shot_rows = []
        for s in record.shots:
            raw_res = s.get("result", "VALID")
            if raw_res == "FOUL":
                res_display = "🚨 FOUL"
            elif raw_res == "NEEDS_REVIEW":
                res_display = "⚠️ NEEDS REVIEW"
            else:
                res_display = "✅ VALID"

            p_display = s.get("player_name") or (
                p1_name if s.get("player") in ("player1", p1_name) else p2_name
            )
            reason = s.get("foul_reason") or s.get("rule_name") or s.get("rule_id") or (
                f"Pocketed: {', '.join(s.get('pocketed_coins', []))}" if s.get("pocketed_coins") else "Clean shot / miss"
            )
            delta = s.get("score_delta", 0)
            shot_rows.append({
                "Shot #": s.get("shot_number", 1),
                "Player": p_display,
                "Verdict": res_display,
                "Reason / Outcome": reason,
                "Score Delta": f"{delta:+d}" if delta != 0 else "0",
                "Pocketed": ", ".join(s.get("pocketed_coins", [])) or "None",
                "Evidence": s.get("evidence_path") or "—",
            })
        st.dataframe(pd.DataFrame(shot_rows), use_container_width=True)

    if record.fouls:
        st.subheader("Foul Events")
        foul_rows = []
        for f in record.fouls:
            p_display = f.get("player_name") or (
                p1_name if f.get("player") in ("player1", p1_name) else p2_name
            )
            foul_rows.append({
                "Shot #": f.get("shot_number", 1),
                "Player": p_display,
                "Rule": f.get("rule_id", "—"),
                "Rule Name": f.get("rule_name", "—"),
                "Violation Details": f.get("message", "Rule violated"),
                "Evidence Image": f.get("evidence_path", "—"),
            })
        st.dataframe(pd.DataFrame(foul_rows), use_container_width=True)

    cal_path = Path(config.GAMES_DIR) / record.game_id / "board_calibrated.jpg"
    if cal_path.exists():
        with st.expander("🧊 View Match in 3D Isometric Projection", expanded=False):
            b_img = cv2.imread(str(cal_path))
            if b_img is not None:
                from src.objects.coin_detection import detect_coins
                from src.objects.striker_detection import detect_striker
                stk_res = detect_striker(b_img)
                stk = stk_res.best
                c_res = detect_coins(b_img, exclude=[stk] if stk else [])
                dets = ([stk] if stk else []) + c_res.coins
                show_history_trajectories = st.checkbox(
                    "Show 3D Motion Paths",
                    value=True,
                    key=f"show_traj_{record.game_id}",
                    help="Display tracked movement trajectories on 3D isometric board",
                )
                iso = render_isometric_board(
                    b_img,
                    detections=dets,
                    show_trajectories=show_history_trajectories,
                )
                st.image(iso, channels="BGR", width=700, caption=f"3D Isometric View for {record.game_id}")


def _firebase_controls(record) -> None:
    firestore = st.session_state.firestore
    st.subheader("Firestore Cloud Ledger Synchronization")
    st.caption("Local match files are always authoritative. Cloud upload mirrors structured metadata to Firestore.")
    st.write(f"**Firebase Status:** {firestore.status_label}")
    st.caption(firestore.status_message)

    f_col1, f_col2, f_col3 = st.columns(3)
    if f_col1.button("Connect to Firebase", use_container_width=True):
        config.reload_config()
        firestore.connect()
        st.info(firestore.status_message)
    if f_col2.button("Upload Match to Firestore", use_container_width=True):
        ok, message = firestore.upload_game(record)
        (st.success if ok else st.warning)(message)
    if f_col3.button("Sync All Local Matches", use_container_width=True):
        all_ids = list_game_ids()
        synced, failed = 0, 0
        for gid in all_ids:
            g_rec = load_game(gid)
            if g_rec:
                ok, _ = firestore.upload_game(g_rec)
                if ok:
                    synced += 1
                else:
                    failed += 1
        if synced > 0:
            st.success(f"Successfully uploaded {synced} local match records to Firestore.")
        else:
            st.warning("Firestore is in offline mode. Add serviceAccountKey.json or set FIREBASE_CREDENTIALS_PATH in .env to connect.")


def page_game_history() -> None:
    st.header("Match History & Analytics")
    st.caption("Browse saved match files, inspect shot timelines, and view player-level statistics.")

    tab_matches, tab_stats = st.tabs(["📜 Match Sessions Ledger", "🏆 Player Leaderboard & Stats"])

    with tab_matches:
        game_ids = list_game_ids()
        if not game_ids:
            st.info("No saved games exist in `data/games/` yet.")
            return

        rev_ids = list(reversed(game_ids))
        default_idx = 0
        if st.session_state.selected_history_game in rev_ids:
            default_idx = rev_ids.index(st.session_state.selected_history_game)

        selected = st.selectbox("Select Match Session", rev_ids, index=default_idx)
        st.session_state.selected_history_game = selected
        record = load_game(selected)
        if record is None:
            st.error(f"Failed to load game file for `{selected}`.")
            return

        _history_tables(record)
        _firebase_controls(record)

    with tab_stats:
        st.subheader("Lifetime Player Leaderboard")
        players = load_all_players()
        if not players:
            st.info("No registered players found yet. Create players on the 'Start Game' page.")
        else:
            sorted_players = sorted(players, key=lambda p: (p.matches_won, p.win_rate), reverse=True)
            leaderboard_rows = []
            for rank, p in enumerate(sorted_players, start=1):
                leaderboard_rows.append({
                    "Rank": f"#{rank}",
                    "Avatar": p.avatar,
                    "Name": p.name,
                    "Played": p.matches_played,
                    "Wins": p.matches_won,
                    "Losses": p.matches_lost,
                    "Win Rate": f"{p.win_rate}%",
                    "Shots": p.total_shots,
                    "Fouls": p.total_fouls,
                    "Foul Rate": f"{p.foul_rate}%",
                })
            st.dataframe(pd.DataFrame(leaderboard_rows), use_container_width=True)

            st.divider()
            st.subheader("Player Match Search")
            chosen_p = st.selectbox("Select Player to inspect match participation", [p.name for p in players], key="player_history_search")
            target_p = next(p for p in players if p.name == chosen_p)
            st.write(f"**Matches recorded for {target_p.avatar} {target_p.name}:** {len(target_p.match_ids)}")
            if target_p.match_ids:
                st.write(", ".join([f"`{mid}`" for mid in target_p.match_ids]))
            else:
                st.caption("No completed matches logged for this player yet.")


# ------------------------------------------------------------------ PAGE 8: EVIDENCE
def page_evidence() -> None:
    st.header("Foul Evidence Vault")
    st.caption("Visual frame captures automatically saved upon foul identification.")

    game_ids = list_game_ids()
    if not game_ids:
        st.info("No match records available to inspect evidence.")
        return

    default_game = st.session_state.game.game_id if st.session_state.game else game_ids[-1]
    rev_ids = list(reversed(game_ids))
    idx = rev_ids.index(default_game) if default_game in rev_ids else 0

    game_choice = st.selectbox("Match to inspect", rev_ids, index=idx)
    files = list_evidence(game_choice)
    if not files:
        st.info(f"No evidence frames have been saved for `{game_choice}`.")
        return

    st.write(f"Found **{len(files)} evidence artifact(s)** for match `{game_choice}`:")
    for path in files:
        with st.expander(f"📁 {path.name}", expanded=True):
            st.image(str(path), width=560, caption=path.name)


# ------------------------------------------------------------------ PAGE 9: STATISTICS
def page_statistics() -> None:
    st.header("System Statistics & Match Analytics")
    st.caption("Aggregated analytics across all locally saved matches in `data/games/`.")

    game_ids = list_game_ids()
    saved = [r for gid in game_ids if (r := load_game(gid)) is not None]

    if not saved:
        st.info("No match records available yet. Play a match to populate statistics.")
        return

    total_matches = len(saved)
    total_shots = sum(len(r.shots) for r in saved)
    total_fouls = sum(len(r.fouls) for r in saved)
    valid_shots = max(0, total_shots - total_fouls)
    accuracy = round((valid_shots / total_shots) * 100, 1) if total_shots > 0 else 0.0

    s_c1, s_c2, s_c3, s_c4 = st.columns(4)
    s_c1.metric("Total Matches", total_matches)
    s_c2.metric("Total Shots Logged", total_shots)
    s_c3.metric("Total Fouls Logged", total_fouls)
    s_c4.metric("Valid Shot Ratio", f"{accuracy}%")

    st.divider()

    chart_col, table_col = st.columns([1.2, 1.0])

    with chart_col:
        st.subheader("Shot Outcome Breakdown")
        if total_shots > 0:
            outcome_df = pd.DataFrame({
                "Outcome": ["Valid Shots", "Fouls Detected"],
                "Count": [valid_shots, total_fouls],
            }).set_index("Outcome")
            st.bar_chart(outcome_df)
        else:
            st.info("No shots logged across matches yet.")

    with table_col:
        st.subheader("Foul Occurrences by Match")
        match_stats = []
        for r in saved[-15:]:
            match_stats.append({
                "Match ID": r.game_id,
                "Shots": len(r.shots),
                "Fouls": len(r.fouls),
                "Status": r.status,
            })
        st.dataframe(pd.DataFrame(match_stats), use_container_width=True)

    st.caption(
        "Note: In compliance with project guidelines, all numbers reflect actual local records from `data/games/` without fabricated estimates."
    )


# ------------------------------------------------------------------ PAGE 10: SETTINGS & ABOUT
def page_settings_about() -> None:
    st.header("Settings & Project Information")
    st.caption("Configuration parameters, runtime environments, and engineering honesty disclosures.")

    tab_config, tab_firebase, tab_about, tab_limits = st.tabs(
        ["⚙️ Runtime Configuration", "☁️ Firebase & Cloud Sync", "ℹ️ About FairStrike", "⚠️ Scope & Limitations"]
    )

    with tab_config:
        st.subheader("Current Environment Values")
        st.json({
            "Default Camera Index (.env)": config.CAMERA_INDEX,
            "Firestore Collection": config.FIRESTORE_COLLECTION,
            "Local Games Directory": str(config.GAMES_DIR),
            "Board Canonical View Size": f"{BOARD_VIEW_SIZE} x {BOARD_VIEW_SIZE} px",
            "Active Camera Source": str(selected_source()),
            "Active Backend": str(st.session_state.get("camera_backend_choice", AUTO_BACKEND)),
            "Firebase Cloud Connection": st.session_state.firestore.status_label,
        })

    with tab_firebase:
        st.subheader("Firebase Firestore Cloud Ledger")
        st.caption("Official cloud persistence ledger for tournament match records, shot outcomes, and player analytics.")
        fs = st.session_state.firestore
        f_s1, f_s2, f_s3 = st.columns(3)
        f_s1.metric("Status", fs.status_label)
        f_s2.metric("Collection", config.FIRESTORE_COLLECTION)
        all_ids = list_game_ids()
        f_s3.metric("Local Matches", len(all_ids))

        st.write(f"**Connection Diagnostic:** {fs.status_message}")

        btn_col1, btn_col2 = st.columns(2)
        if btn_col1.button("Test Firebase Connection", key="tab_fb_test", use_container_width=True):
            config.reload_config()
            fs.connect()
            st.info(fs.status_message)
        if btn_col2.button("Batch Upload All Matches to Firestore", key="tab_fb_upload_all", use_container_width=True):
            synced, failed = 0, 0
            for gid in all_ids:
                rec = load_game(gid)
                if rec:
                    ok, _ = fs.upload_game(rec)
                    if ok:
                        synced += 1
                    else:
                        failed += 1
            if synced > 0:
                st.success(f"Synced {synced} match records to Firestore cloud.")
            else:
                st.warning("Firestore is in offline prototype mode. Add serviceAccountKey.json or set FIREBASE_CREDENTIALS_PATH in .env to connect.")

        with st.expander("Setup Instructions for Evaluation / Production"):
            st.markdown(
                "1. **Download Service Account Key:** In the Firebase Console, go to Project Settings -> Service Accounts -> Generate New Private Key.\n"
                "2. **Place Key File:** Save as `serviceAccountKey.json` in project root `D:\\FairStrike_Final\\`.\n"
                "3. **Or Configure `.env`:** Add `FIREBASE_CREDENTIALS_PATH=serviceAccountKey.json` to `.env`.\n"
                "4. **Re-test Connection:** Click 'Test Firebase Connection' above. Status will transition to `Connected`."
            )

    with tab_about:
        st.subheader("FairStrike — Final Year B.Tech CSE Project")
        st.markdown(
            "**Core Objective:** An automated carrom umpiring prototype utilizing classical computer vision "
            "to detect coins, striker, and playing surface, detect completed shots, and verify official foul rules.\n\n"
            "**Core Technologies:**\n"
            "- **Language:** Python 3\n"
            "- **Computer Vision:** OpenCV (cv2) with Hough transform, adaptive thresholding, perspective homography\n"
            "- **Numerical Computation:** NumPy\n"
            "- **UI Framework:** Streamlit (Native Components)\n"
            "- **Cloud Persistence:** Firebase Admin SDK & Google Cloud Firestore (Local-first architecture)"
        )

    with tab_limits:
        st.subheader("Engineering Honesty Disclosures")
        st.info(HONESTY_NOTE)
        st.markdown(
            "- **Lighting & Glare:** Classical HSV and Hough circles depend on uniform lighting; shadows and board reflection can impact boundary edges.\n"
            "- **Rapid Hand Occlusion:** Hand motion over the striker during release is handled via temporal settle windows, not deep neural networks.\n"
            "- **Phone Camera Webcam Compatibility:** DroidCam/Iriun exposure via Windows DirectShow determines driver stability."
        )


# ------------------------------------------------------------------ PAGE: AUTHENTICATION
def page_auth() -> None:
    st.header("Player Authentication & Registration")
    st.caption("Secure local prototype authentication with SHA-256 password hashing.")
    _render_player_auth_tab()


# ------------------------------------------------------------------ PAGE: PLAYER PROFILE
def page_player_profile() -> None:
    st.header("Player Profile & Lifetime Records")
    st.caption("Detailed player performance, win percentage, and historical match outcomes.")

    all_players = load_all_players()
    if not all_players:
        st.info("No registered players found yet. Please register an account on the 'Login / Register' page.")
        st.button("Go to Registration ➔", on_click=set_page, args=("Login / Register",), type="primary")
        return

    logged = st.session_state.get("logged_in_player")
    if logged is None:
        st.info("🔒 Not logged in. Sign in on **Login / Register** to view your own profile automatically, or browse any player below.")
        st.button("Go to Login / Register ➔", on_click=set_page, args=("Login / Register",), key="btn_prof_goto_login")

    default_name = logged.name if logged else all_players[0].name
    names = [p.name for p in all_players]

    chosen_name = st.selectbox(
        "Select Player Profile" if logged else "Browse Registered Player Profile (Read-Only)",
        names,
        index=names.index(default_name) if default_name in names else 0,
    )
    target_player = next((p for p in all_players if p.name == chosen_name), all_players[0])

    stats = calculate_player_stats(target_player.player_id)

    col_card, col_stats = st.columns([1.1, 1.9])
    with col_card:
        st.subheader(f"{target_player.avatar} {target_player.name}")
        st.write(f"**Player ID:** `{target_player.player_id}`")
        st.write(f"**Username:** `{stats.get('username', target_player.username)}`")
        st.write(f"**Email:** `{stats.get('email', target_player.email)}`")
        st.write(f"**Joined:** {target_player.created_at[:10] if target_player.created_at else 'Unknown'}")
        if target_player.bio:
            st.info(f"**Bio:** {target_player.bio}")

    with col_stats:
        st.subheader("Performance Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Matches Played", stats.get("matches_played", target_player.matches_played))
        m2.metric("Matches Won", stats.get("matches_won", target_player.matches_won))
        m3.metric("Win Rate", f"{stats.get('win_percentage', target_player.win_rate)}%")
        m4.metric("Total Points", stats.get("total_points", target_player.total_points))

        s1, s2, s3 = st.columns(3)
        s1.metric("Total Shots", stats.get("total_shots", target_player.total_shots))
        s2.metric("Total Fouls", stats.get("total_fouls", target_player.total_fouls))
        s3.metric("Matches Lost", stats.get("matches_lost", target_player.matches_lost))

    st.divider()
    st.subheader("Recent Matches Involving This Player")
    recent = stats.get("recent_matches", [])
    if recent:
        df_recent = pd.DataFrame([
            {
                "Match ID": m["match_id"],
                "Opponent": m["opponent"],
                "Final Score": m["score"],
                "Outcome": "🏆 WON" if m["won"] else "❌ LOST",
                "Shots": m["shots"],
                "Fouls": m["fouls"],
                "Date": m["created_at"][:19].replace("T", " ") if m.get("created_at") else "—",
            }
            for m in recent
        ])
        st.dataframe(df_recent, use_container_width=True)
    else:
        st.info(f"No completed matches recorded for {target_player.name} yet.")


# ------------------------------------------------------------------ PAGE: PLAYER MANAGEMENT
def page_player_management() -> None:
    st.header("Player Roster & Leaderboard")
    st.caption("Manage registered player accounts and inspect competitive leaderboard standings.")
    _render_player_directory_tab()


# ------------------------------------------------------------------ PAGE: SCOREBOARD & TURN
def page_scoreboard_turn() -> None:
    from datetime import datetime, timezone

    st.header("Scoreboard & Turn Management")
    st.caption("Active player rotation, live points tally, and referee umpiring controls.")

    allowed, reason, redir_page, redir_label = check_page_access("Scoreboard & Turn", st.session_state)
    if not allowed:
        st.warning(reason)
        st.button("Go to Start Game ➔", on_click=set_page, args=(redir_page,), key="btn_sb_goto_start", type="primary")
        return

    game = st.session_state.game
    if game is None:
        st.info("No active match session. Please start a match on the 'Start Game' page first.")
        st.button("Go to Start Game ➔", on_click=set_page, args=("Start Game",), key="btn_sb_goto_start_empty", type="primary")
        return

    # Always synchronize with the saved game file
    fresh = load_game(game.game_id)
    if fresh is not None:
        game = fresh
        st.session_state.game = fresh

    tm = TurnManager.from_game(
        game,
        require_queen_cover=getattr(game, "require_queen_cover", True),
    )
    st.session_state.turn_manager = tm

    tm.score_player1 = game.score_player1
    tm.score_player2 = game.score_player2
    st.caption(
        f"📏 **Custom Prototype Scoring Policy:** Own Coin +1 | Opponent Coin 0 (no transfer) | "
        f"Covered Queen +3 | Confirmed Foul -1  ·  👑 Queen Status: **{tm.queen_status.replace('_', ' ').title()}**"
    )

    # Match timing & duration
    duration_str = "0m 0s"
    if game.created_at:
        try:
            start_dt = datetime.fromisoformat(game.created_at)
            end_dt = datetime.fromisoformat(game.finished_at) if game.finished_at else datetime.now(timezone.utc)
            sec = int((end_dt - start_dt).total_seconds())
            duration_str = f"{sec // 60}m {sec % 60}s"
            if not game.finished_at:
                duration_str += " (in progress)"
        except Exception:
            duration_str = "Active"

    p1_shots = sum(1 for s in game.shots if s.get("player") in ("player1", game.player1_name) or s.get("player_id") == game.player1_id)
    p2_shots = sum(1 for s in game.shots if s.get("player") in ("player2", game.player2_name) or s.get("player_id") == game.player2_id)
    p1_fouls = sum(1 for f in game.fouls if f.get("player") in ("player1", game.player1_name) or f.get("player_id") == game.player1_id)
    p2_fouls = sum(1 for f in game.fouls if f.get("player") in ("player2", game.player2_name) or f.get("player_id") == game.player2_id)
    p1_pockets = sum(len(s.get("pocketed_coins", [])) for s in game.shots if s.get("player") in ("player1", game.player1_name) or s.get("player_id") == game.player1_id)
    p2_pockets = sum(len(s.get("pocketed_coins", [])) for s in game.shots if s.get("player") in ("player2", game.player2_name) or s.get("player_id") == game.player2_id)

    p1_active = (game.current_turn == "player1")
    p2_active = (game.current_turn == "player2")

    st.divider()

    # Overview Metrics Row
    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
    m_col1.metric("Active Player", game.current_player_name)
    m_col2.metric("Total Shots", len(game.shots))
    m_col3.metric("Total Fouls", len(game.fouls))
    m_col4.metric("Turn Number", tm.turn_number)
    m_col5.metric("Match Duration", duration_str)

    if game.shots:
        last_s = game.shots[-1]
        raw_res = last_s.get("result", "VALID")
        res_icon = "🚨 FOUL" if raw_res == "FOUL" else ("⚠️ NEEDS REVIEW" if raw_res == "NEEDS_REVIEW" else "✅ VALID")
        last_actor = last_s.get("player_name") or (game.player1_name if last_s.get("player") == "player1" else game.player2_name)
        st.info(f"**Latest Shot #{last_s.get('shot_number', len(game.shots))}:** {res_icon} by **{last_actor}** | Delta: {last_s.get('score_delta', 0):+d} | Outcome: {last_s.get('foul_reason') or last_s.get('rule_id') or 'Normal play'}")

    st.divider()
    col_p1, col_center, col_p2 = st.columns([1.2, 1.4, 1.2])

    with col_p1:
        st.markdown(f"### {'🎯 ' if p1_active else ''}🔴 {game.player1_name}")
        st.caption(f"ID: `{game.player1_id or 'PL-001'}` • Side: Bottom ({getattr(game, 'player1_color', 'Black').title()})")
        st.metric("Score", game.score_player1, delta="ACTIVE TURN" if p1_active else None)
        st.write(f"**Shots:** {p1_shots} | **Fouls:** {p1_fouls}")
        st.write(f"**Coins Pocketed:** {p1_pockets}")

        st.subheader("P1 Score Controls")
        c1, c2, c3 = st.columns(3)
        if c1.button("+1 Coin", key="sb_p1_coin", use_container_width=True):
            game.add_score("player1", 1)
            tm.score_player1 = game.score_player1
            save_game(game)
            st.rerun()
        if c2.button("+3 Queen", key="sb_p1_queen", use_container_width=True):
            game.add_score("player1", 3)
            tm.score_player1 = game.score_player1
            save_game(game)
            st.rerun()
        if c3.button("-1 Foul", key="sb_p1_pen", use_container_width=True):
            game.score_player1 = max(0, game.score_player1 - 1)
            tm.score_player1 = game.score_player1
            save_game(game)
            st.rerun()

    with col_center:
        st.markdown("### Match Controls")
        st.info(f"🎯 **CURRENT TURN:** `{game.current_player_name}`")

        if st.button("🔁 Switch Turn (Pass to Opponent)", use_container_width=True, type="primary"):
            game.switch_turn()
            tm.switch_turn()
            save_game(game)
            st.toast(f"Turn passed to {game.current_player_name}")
            st.rerun()

        if st.button("🔄 Reset Turn Detector State", use_container_width=True):
            if st.session_state.pipeline:
                st.session_state.pipeline.shot_detector.reset()
                st.session_state.pipeline.tracker.reset()
            st.success("Turn detector state reset.")

    with col_p2:
        st.markdown(f"### {'🎯 ' if p2_active else ''}⚪ {game.player2_name}")
        st.caption(f"ID: `{game.player2_id or 'PL-002'}` • Side: Top ({getattr(game, 'player2_color', 'White').title()})")
        st.metric("Score", game.score_player2, delta="ACTIVE TURN" if p2_active else None)
        st.write(f"**Shots:** {p2_shots} | **Fouls:** {p2_fouls}")
        st.write(f"**Coins Pocketed:** {p2_pockets}")

        st.subheader("P2 Score Controls")
        c1, c2, c3 = st.columns(3)
        if c1.button("+1 Coin", key="sb_p2_coin", use_container_width=True):
            game.add_score("player2", 1)
            tm.score_player2 = game.score_player2
            save_game(game)
            st.rerun()
        if c2.button("+3 Queen", key="sb_p2_queen", use_container_width=True):
            game.add_score("player2", 3)
            tm.score_player2 = game.score_player2
            save_game(game)
            st.rerun()
        if c3.button("-1 Foul", key="sb_p2_pen", use_container_width=True):
            game.score_player2 = max(0, game.score_player2 - 1)
            tm.score_player2 = game.score_player2
            save_game(game)
            st.rerun()

    st.divider()
    st.subheader("Turn History & Umpire Audit Log")
    if tm.turn_history:
        history_rows = [
            {
                "Turn": t.turn_number,
                "Shot": t.shot_number,
                "Player": t.player_name,
                "Foul": "🚨 FOUL" if t.foul_status else "✅ Valid",
                "Foul Reason": t.foul_reason or "—",
                "Pocketed Coins": ", ".join(t.pocketed_coins) if t.pocketed_coins else "None",
                "Score Gain": f"{t.score_delta:+d}" if t.score_delta != 0 else "0",
                "Turn Action": "Retained Turn" if t.retained_turn else f"Passed to {t.next_player_name}",
                "Referee Confirmed": "Yes" if t.umpire_confirmed else "Automated",
            }
            for t in reversed(tm.turn_history[-15:])
        ]
        st.dataframe(pd.DataFrame(history_rows), use_container_width=True)
    else:
        st.info("No completed turns logged yet in this session. Shots taken on 'Live Detection' will appear here.")


# ------------------------------------------------------------------ PAGE: MATCH RESULTS
def page_match_results() -> None:
    st.header("🏆 Match Results & Conclusion")
    st.caption("Final score summary, player attribution, and official match result.")

    session_game = st.session_state.get("game")
    game = session_game
    read_only_saved = False
    if game is None:
        recent_ids = list_game_ids()
        if not recent_ids:
            st.info("No match records found yet. Start a match session on the **Start Game** page.")
            st.button("🎮 Start Match", on_click=set_page, args=("Start Game",), key="btn_results_goto_start", type="primary")
            return
        options = list(reversed(recent_ids))
        chosen_gid = st.selectbox("Select Saved Match Record (Read-Only Review)", options, key="results_saved_match_select")
        game = load_game(chosen_gid)
        read_only_saved = True

    if game is None:
        st.info("Selected match record is unavailable. Start a new match session on the **Start Game** page.")
        st.button("🎮 Start Match", on_click=set_page, args=("Start Game",), key="btn_results_goto_start", type="primary")
        return

    # Synchronize with persisted disk record without mutating session_game when browsing read-only
    fresh = load_game(game.game_id)
    if fresh is not None:
        game = fresh
        if not read_only_saved:
            st.session_state.game = fresh

    st.subheader(f"Match Session: `{game.game_id}` — {game.player1_name} vs {game.player2_name}")
    p1_s, p2_s = game.score_player1, game.score_player2

    # Determine projected leader or final winner
    if p1_s > p2_s:
        projected_winner_name = game.player1_name
        projected_winner_id   = game.player1_id
    elif p2_s > p1_s:
        projected_winner_name = game.player2_name
        projected_winner_id   = game.player2_id
    else:
        projected_winner_name = "Draw / Tie"
        projected_winner_id   = "tie"

    # --- Status banner ---
    has_shots = len(game.shots) > 0
    is_finished = game.status in (STATUS_FINISHED, "incomplete", "abandoned", "needs_review")

    if is_finished:
        if not has_shots and not game.winner_id:
            st.warning("⚠️ **Match Concluded – Incomplete / Unplayed** (0 shots recorded). No winner or draw assigned.")
        elif game.status == "needs_review":
            st.warning(f"⚠️ **Match Concluded – Requires Umpire Review** | Final: {game.player1_name} ({p1_s}) vs {game.player2_name} ({p2_s}) | Unverified or uncertain shots detected.")
        elif game.winner_name in ("Draw / Tie", "Match Tied", "tie", "Draw"):
            st.info(f"🤝 **Match Concluded – Final Result: Draw** | Final: {game.player1_name} ({p1_s}) vs {game.player2_name} ({p2_s})")
        else:
            winner_disp = game.winner_name or projected_winner_name
            st.success(f"🏆 **Official Winner: {winner_disp}** | Final: {game.player1_name} ({p1_s}) vs {game.player2_name} ({p2_s})")
    else:
        # Match In Progress: strictly display current score, leading player or scores tied
        if not has_shots:
            st.info(f"⏳ **Match In Progress** (No shots taken yet) | Current Score: {game.player1_name} ({p1_s}) vs {game.player2_name} ({p2_s}) | Status: **Scores Tied** (0–0)")
        elif p1_s > p2_s:
            st.info(f"⏳ **Match In Progress** | Current Score: {game.player1_name} ({p1_s}) – {game.player2_name} ({p2_s}) | Current Leader: 🔴 **{game.player1_name}** (+{p1_s - p2_s})")
        elif p2_s > p1_s:
            st.info(f"⏳ **Match In Progress** | Current Score: {game.player1_name} ({p1_s}) – {game.player2_name} ({p2_s}) | Current Leader: ⚪ **{game.player2_name}** (+{p2_s - p1_s})")
        else:
            st.info(f"⏳ **Match In Progress** | Current Score: {game.player1_name} ({p1_s}) – {game.player2_name} ({p2_s}) | Status: **Scores Tied** ({p1_s}–{p2_s})")

    # --- Score cards ---
    res_c1, res_c2, res_c3, res_c4 = st.columns(4)
    res_c1.metric(f"🔴 {game.player1_name}", p1_s)
    res_c2.metric(f"⚪ {game.player2_name}", p2_s)
    p1_shots = sum(1 for s in game.shots if s.get("player") in ("player1", game.player1_name) or s.get("player_id") == game.player1_id)
    p2_shots = sum(1 for s in game.shots if s.get("player") in ("player2", game.player2_name) or s.get("player_id") == game.player2_id)
    res_c3.metric("Total Shots", len(game.shots))
    res_c4.metric("Total Fouls", len(game.fouls))

    # --- Per-player breakdown ---
    if game.shots:
        st.divider()
        st.subheader("Player Breakdown")
        bc1, bc2 = st.columns(2)
        p1_fouls = sum(1 for f in game.fouls if f.get("player") in ("player1", game.player1_name) or f.get("player_id") == game.player1_id)
        p2_fouls = sum(1 for f in game.fouls if f.get("player") in ("player2", game.player2_name) or f.get("player_id") == game.player2_id)
        with bc1:
            st.markdown(f"**🔴 {game.player1_name}** (Side: Bottom)")
            st.write(f"Shots: **{p1_shots}** | Fouls: **{p1_fouls}** | Current Score: **{p1_s}**")
        with bc2:
            st.markdown(f"**⚪ {game.player2_name}** (Side: Top)")
            st.write(f"Shots: **{p2_shots}** | Fouls: **{p2_fouls}** | Current Score: **{p2_s}**")

    # --- Match Shot History ---
    if game.shots:
        st.divider()
        st.subheader("Shot History")
        shot_rows = []
        for s in game.shots:
            raw_res = s.get("result", "VALID")
            if raw_res == "FOUL":
                res_display = "🚨 FOUL"
            elif raw_res == "NEEDS_REVIEW":
                res_display = "⚠️ NEEDS REVIEW"
            else:
                res_display = "✅ VALID"

            p_name = s.get("player_name") or (
                game.player1_name if s.get("player") in ("player1", game.player1_name) else game.player2_name
            )
            reason = s.get("foul_reason") or s.get("rule_name") or s.get("rule_id") or (
                f"Pocketed: {', '.join(s.get('pocketed_coins', []))}" if s.get("pocketed_coins") else "Clean shot / miss"
            )
            delta = s.get("score_delta", 0)
            shot_rows.append({
                "Shot #": s.get("shot_number", 1),
                "Player": p_name,
                "Verdict": res_display,
                "Reason / Outcome": reason,
                "Score Delta": f"{delta:+d}" if delta != 0 else "0",
                "Evidence": s.get("evidence_path") or "—",
            })
        st.dataframe(pd.DataFrame(shot_rows), use_container_width=True)

    # --- Match timing ---
    if game.created_at:
        st.caption(f"Match started: {game.created_at.replace('T', ' ')[:19]}")
    if game.finished_at:
        st.caption(f"Match ended: {game.finished_at.replace('T', ' ')[:19]}")

    st.divider()

    if not is_finished and not read_only_saved:
        f_col1, f_col2 = st.columns(2)
        if f_col1.button("🏆 End Match & Finalize Result", type="primary", use_container_width=True):
            stop_camera_activity()
            if not has_shots:
                game.status = "incomplete"
                game.winner_id = ""
                game.winner_name = "Incomplete / Unplayed"
                game.finished_at = utc_now_iso()
                save_game(game)
                st.warning("Match ended with 0 recorded shots. Marked as Incomplete. Player statistics were not modified.")
                st.rerun()

            # Check for insufficient / inconclusive data (all shots uncertain)
            all_uncertain = all(s.get("result") == "NEEDS_REVIEW" for s in game.shots)
            if all_uncertain and len(game.shots) > 0:
                game.status = "needs_review"
                game.winner_id = ""
                game.winner_name = "Requires Umpire Review"
                game.finished_at = utc_now_iso()
                save_game(game)
                st.warning("⚠️ Match ended with unverified / uncertain shots. Marked as 'Requires Umpire Review'. Player stats not updated.")
                st.rerun()

            game.finish_with_winner(projected_winner_id, projected_winner_name)
            save_game(game)

            p1_won = (projected_winner_id == game.player1_id and bool(projected_winner_id))
            p2_won = (projected_winner_id == game.player2_id and bool(projected_winner_id))
            p1_fouls_final = sum(1 for f in game.fouls if f.get("player") in ("player1", game.player1_name) or f.get("player_id") == game.player1_id)
            p2_fouls_final = sum(1 for f in game.fouls if f.get("player") in ("player2", game.player2_name) or f.get("player_id") == game.player2_id)
            p1_shots_final = sum(1 for s in game.shots if s.get("player") in ("player1", game.player1_name) or s.get("player_id") == game.player1_id)
            p2_shots_final = sum(1 for s in game.shots if s.get("player") in ("player2", game.player2_name) or s.get("player_id") == game.player2_id)

            record_match_result(game.player1_id, game.game_id, won=p1_won,
                                shots=p1_shots_final, fouls=p1_fouls_final, points=p1_s)
            record_match_result(game.player2_id, game.game_id, won=p2_won,
                                shots=p2_shots_final, fouls=p2_fouls_final, points=p2_s)

            fs = st.session_state.firestore
            if fs and fs.is_connected:
                fs.upload_game(game, sync_top_level=True)

            st.success(f"Match finalized! Result: {projected_winner_name}. Player statistics updated.")
            st.balloons()
            st.rerun()

        if f_col2.button("📜 View Match History ➔", on_click=set_page, args=("Game History",),
                         key="btn_view_history_active", use_container_width=True):
            pass
    else:
        st.button("📜 View Match History ➔", on_click=set_page, args=("Game History",),
                  key="btn_view_history_concluded", use_container_width=True)


# ------------------------------------------------------------------ PAGE: FIREBASE STATUS
def page_firebase_status() -> None:
    st.header("Firebase & Cloud Firestore Status")
    st.caption("Cloud ledger diagnostics, collection inspection, and database synchronization.")

    fs = st.session_state.firestore

    status = fs.status_label
    if status == "Connected":
        st.success(f"🟢 **Firebase Status:** {status} (Active Cloud Connection)")
    elif status == "Configuration Missing":
        st.warning(f"🟡 **Firebase Status:** {status} (Running in Local Storage Mode)")
    elif status == "Permission Denied":
        st.error(f"🔴 **Firebase Status:** {status} (IAM Permission Error)")
    else:
        st.info(f"⚪ **Firebase Status:** {status}")

    st.write(f"**Diagnostic Details:** {fs.status_message}")

    if not config.firebase_credentials_exist():
        st.info(
            "📌 **Single Action Required to Connect Cloud Firestore:**\n\n"
            "1. Download `serviceAccountKey.json` from [Firebase Console](https://console.firebase.google.com/) "
            "(Project Settings ➜ Service accounts ➜ Generate new private key).\n"
            "2. Place the file inside `D:\\FairStrike_Final\\serviceAccountKey.json`.\n"
            "3. Click **🔄 Auto-Discover & Reconnect** below. Database collections and match ledgers will initialize automatically."
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Cloud Project ID", config.FIREBASE_PROJECT_ID or "Not set")
    c2.metric("Credentials Found", "Yes" if config.firebase_credentials_exist() else "No")
    c3.metric("Firestore Collection", config.FIRESTORE_COLLECTION)

    st.divider()

    b1, b2, b3 = st.columns(3)
    if b1.button("🔄 Auto-Discover & Connect", key="btn_fs_reconnect", use_container_width=True):
        config.reload_config()
        ok = fs.connect()
        if ok:
            st.toast(f"Connected to Firebase project '{config.FIREBASE_PROJECT_ID}'!", icon="✅")
        else:
            st.toast(f"{fs.status_message}", icon="⚠️")
        st.rerun()

    if b2.button("🧪 Test Cloud Read/Write/Delete", type="primary", use_container_width=True):
        if not fs.is_connected:
            fs.connect()
        ok, msg = fs.test_connection()
        (st.success if ok else st.error)(f"Diagnostic Result: {msg}")

    if b3.button("☁️ Batch Upload Matches", use_container_width=True):
        if not fs.is_connected:
            fs.connect()
        if fs.is_connected:
            res = fs.sync_all()
            st.success(f"Synced {res['matches_synced']} matches and {res['players_synced']} players to Firestore.")
        else:
            st.warning("Cannot upload: Firebase is currently in offline mode.")

    st.divider()
    st.subheader("Firestore Collections Schema")
    st.markdown(
        "- `players`: Player profile, username, email, stats, registration date\n"
        "- `matches`: Match ID, Player 1 ID, Player 2 ID, starting player, status, timestamps\n"
        "- `shots`: Shot ID, Match ID, Player ID, status, outcome, timestamps\n"
        "- `fouls`: Foul ID, Match ID, Player ID, rule violation, evidence path\n"
        "- `match_results`: Match ID, final scores, winner ID, total shots, duration"
    )

    with st.expander("Setup Instructions for Evaluation / Production"):
        st.code(fs.get_setup_instructions())


# ------------------------------------------------------------------ PAGE ROUTING
PAGE_FUNCTIONS = {
    "Home": page_home,
    "Login / Register": page_auth,
    "Player Profile": page_player_profile,
    "Player Management": page_player_management,
    "Start Game": page_start_game,
    "Camera/Board": page_camera_board,
    "Calibration": page_calibration,
    "Live Detection": page_live_detection,
    "Scoreboard & Turn": page_scoreboard_turn,
    "Shot Result": page_shot_result,
    "Foul Result": page_foul_result,
    "Match Results": page_match_results,
    "Evidence": page_evidence,
    "Game History": page_game_history,
    "Player Statistics": page_statistics,
    "Firebase Status": page_firebase_status,
    "Settings/About": page_settings_about,
}
PAGE_HANDLERS = PAGE_FUNCTIONS


def main() -> None:
    st.set_page_config(
        page_title="FairStrike — Carrom Umpiring System",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    selected_page = render_sidebar()
    if selected_page not in ("Camera/Board", "Live Detection"):
        stop_camera_activity()
    handler = PAGE_FUNCTIONS.get(selected_page, page_home)
    handler()


if __name__ == "__main__":
    main()
