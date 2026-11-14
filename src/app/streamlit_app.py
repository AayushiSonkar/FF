import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Imported before cv2 on purpose: it sets an OpenCV environment option that must exist before cv2 loads.
from src.camera import phone_camera  # noqa: E402,F401

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.board.board_calibration import BOARD_VIEW_SIZE, compute_calibration  # noqa: E402
from src.board.board_capture import board_calibrated_path, save_board_frame, save_image  # noqa: E402
from src.board.board_detection import detect_board  # noqa: E402
from src.board.board_selection import (
    draw_corners_preview,
    save_corners,
    validate_corners,
)# noqa: E402
from src.camera.camera_manager import (  # noqa: E402
    SOURCE_KIND_INDEX,
    SOURCE_KIND_URL,
    CameraManager,
    parse_source,
    scan_cameras,
    source_kind,
)
from src.camera.phone_camera import candidate_backends  # noqa: E402
from src.camera.worker_camera import WorkerCamera, default_worker_backend, use_worker  # noqa: E402
from src.evidence.evidence_manager import list_evidence  # noqa: E402
from src.firebase.firestore_manager import FirestoreManager  # noqa: E402
from src.game_manager import create_game, list_game_ids, load_game  # noqa: E402
from src.objects.detection_common import Detection, sample_color_reference  # noqa: E402
from src.pipeline import FairStrikePipeline  # noqa: E402
from src.rules.rule_engine import RuleEngine  # noqa: E402

PAGES = [
    "Home", "Start Game", "Camera/Board", "Calibration", "Live Detection",
    "Shot Result", "Foul Result", "Evidence", "Game History", "Settings/About",
]
HONESTY_NOTE = (
    "Prototype testing was performed using a simulated/digital carrom-board environment "
    "because a physical board was not available."
)
PHONE_NOTE = (
    "Phone camera software must first expose the phone as a Windows webcam. "
    "FairStrike then selects that webcam through OpenCV. FairStrike does not create the phone-to-PC connection."
)
AUTO_BACKEND = "Auto (try all backends)"
PREVIEW_MAX_FRAMES = 900
PERSISTENT_KEYS = ("camera_kind", "camera_url", "camera_manual_index", "camera_select_index",
                   "camera_backend_choice", "page")


# ------------------------------------------------------------------ state
def init_state() -> None:
    defaults = {
        "game": None, "frame": None, "frame_source": "", "detection": None,
        "corner_defaults": None, "corner_version": 0, "calibration": None,
        "pipeline": None, "last_result": None, "firestore": FirestoreManager(),
        "scan_results": None, "camera_status": "Not tested", "preview_active": False,
        "live_active": False, "capture_request": False, "camera_manual_index": config.CAMERA_INDEX,
        "camera_url": "", "page": PAGES[0], "camera_kind": SOURCE_KIND_INDEX,
        "camera_backend_choice": AUTO_BACKEND, "detection_notice": "",
        "queen_color_reference": None, "striker_color_reference": None,
        "black_color_reference": None, "white_color_reference": None,
        "color_sample_target": None, "color_sample_version": 0, "color_sample_signature": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    # Streamlit deletes the state of widgets that are not rendered in a run. Re-saving these keys keeps the
    # selected camera available on the other pages (for example Live Detection).
    for key in PERSISTENT_KEYS:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def decode_upload(uploaded) -> "np.ndarray | None":
    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def need_game() -> bool:
    if st.session_state.game is None:
        st.warning("Please start a new game first (Start Game page).")
        return False
    return True


def need_pipeline() -> bool:
    if not need_game():
        return False
    if st.session_state.pipeline is None:
        st.warning("Please calibrate the board first (Calibration page).")
        return False
    return True


def stop_camera_activity() -> None:
    """Clear the preview/live flags. The camera itself is released by the loops' finally blocks."""
    st.session_state.preview_active = False
    st.session_state.live_active = False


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
def apply_theme() -> None:
    """Apply the shared visual theme using Streamlit's existing page elements."""
    st.markdown(
        """
        <style>
        :root {
            --fs-bg: #07111f;
            --fs-panel: #101d2e;
            --fs-panel-soft: #13243a;
            --fs-border: #23364d;
            --fs-blue: #3478f6;
            --fs-cyan: #45d5e8;
            --fs-text: #edf4ff;
            --fs-muted: #9aabc1;
        }
        [data-testid="stAppViewContainer"] { background: var(--fs-bg); color: var(--fs-text); }
        [data-testid="stHeader"] { background: rgba(7, 17, 31, .92); }
        [data-testid="stSidebar"] { background: #0b1727; border-right: 1px solid var(--fs-border); }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--fs-muted); }
        [data-testid="stSidebar"] [role="radiogroup"] label { padding: .28rem .45rem; border-radius: .55rem; }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: rgba(52, 120, 246, .18); color: white;
        }
        h1, h2, h3 { color: var(--fs-text); letter-spacing: -.025em; }
        [data-testid="stCaptionContainer"] { color: var(--fs-muted); }
        [data-testid="stMetric"] {
            background: var(--fs-panel); border: 1px solid var(--fs-border);
            padding: 1rem 1.1rem; border-radius: .9rem;
        }
        [data-testid="stMetricLabel"] { color: var(--fs-muted); }
        [data-testid="stButton"] button {
            border-radius: .65rem; border: 1px solid var(--fs-border);
            transition: border-color .15s ease, background .15s ease;
        }
        [data-testid="stButton"] button[kind="primary"] {
            background: var(--fs-blue); border-color: var(--fs-blue); color: white;
        }
        [data-testid="stButton"] button:hover { border-color: var(--fs-cyan); color: white; }
        [data-testid="stAlert"] { border-radius: .75rem; }
        [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--fs-border); border-radius: .75rem; }
        div[data-testid="stExpander"] { border: 1px solid var(--fs-border); border-radius: .75rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_heading(title: str, description: str) -> None:
    """Show a consistent title and short page purpose above each existing workflow."""
    st.title(title)
    st.caption(description)


def render_sidebar() -> str:
    st.sidebar.markdown("# FairStrike")
    st.sidebar.caption("CARROM • COMPUTER VISION")
    page = st.sidebar.radio("Section", PAGES, key="page")
    game = st.session_state.game
    source = selected_source()
    st.sidebar.markdown("---")
    st.sidebar.markdown("**SESSION STATUS**")
    st.sidebar.markdown(f"Game · `{game.game_id if game else 'Not started'}`")
    st.sidebar.markdown(f"Camera · {source if source is not None else 'Not selected'}")
    st.sidebar.markdown(f"Connection · {st.session_state.camera_status}")
    st.sidebar.markdown(f"Calibration · {'Ready' if st.session_state.calibration else 'Pending'}")
    st.sidebar.markdown(f"Firestore · {st.session_state.firestore.status_label}")
    st.sidebar.caption(HONESTY_NOTE)
    return page


# ------------------------------------------------------------------ pages
def page_home() -> None:
    game = st.session_state.game
    game_ids = list_game_ids()
    saved_records = [record for game_id in game_ids if (record := load_game(game_id)) is not None]
    total_shots = sum(len(record.shots) for record in saved_records)
    total_fouls = sum(len(record.fouls) for record in saved_records)

    st.caption("FAIRSTRIKE  /  MATCH OPERATIONS")
    st.title("Carrom, reviewed with computer vision.")
    st.write("AI-Powered Real-Time Carrom Umpiring & Foul Detection System")
    st.caption("Welcome back. Your match dashboard is ready.")
    st.info(HONESTY_NOTE)
    if game:
        st.success(f"Active match: {game.game_id}")
    else:
        st.info("No active match. Select 'Set up a match' to begin.")
        st.subheader("Quick actions")

    start_col, live_col, _ = st.columns([1, 1, 2])
    start_col.button("Set up a match", on_click=lambda: st.session_state.update(page="Start Game"),
                     type="primary", use_container_width=True)
    live_col.button("Open live detection", on_click=lambda: st.session_state.update(page="Live Detection"),
                    use_container_width=True)

    st.subheader("Project at a glance")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Saved matches", len(saved_records))
    metric_cols[1].metric("Shots recorded", total_shots)
    metric_cols[2].metric("Fouls recorded", total_fouls)
    metric_cols[3].metric("Current match", game.game_id if game else "—")

    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Match workflow")
        st.markdown(
            "**01 · Start Game**  Create a local match record.\n\n"
            "**02 · Camera / Board**  Select a camera, test it, then capture or upload a frame.\n\n"
            "**03 · Calibration**  Mark the board corners and create a top-down view.\n\n"
            "**04 · Live Detection**  Track striker and coins, then review shot and rule results.\n\n"
            "**05 · Review**  Open evidence and saved match history."
        )
    with right:
        st.subheader("Latest saved match")
        if saved_records:
            recent = saved_records[-1]
            st.markdown(f"**{recent.game_id}** · {recent.status.title()}")
            st.caption(f"Started: {recent.created_at or 'Date not recorded'}")
            detail_cols = st.columns(2)
            detail_cols[0].metric("Shots", len(recent.shots))
            detail_cols[1].metric("Fouls", len(recent.fouls))
            st.button("View match history", on_click=lambda: st.session_state.update(page="Game History"),
                      use_container_width=True)
        else:
            st.info("No saved matches yet. Start a game to create the first local record.")

    st.caption("Prototype status: classical OpenCV detection. Results are experimental; real-world accuracy has not been measured.")


def page_start_game() -> None:
    page_heading("Start a match", "Create a local match record before setting up the board and camera.")
    if st.button("Start a new game", type="primary", use_container_width=True):
        stop_camera_activity()
        st.session_state.game = create_game()
        st.session_state.pipeline = None
        st.session_state.last_result = None
        st.session_state.queen_color_reference = None
        st.session_state.striker_color_reference = None
        st.session_state.black_color_reference = None
        st.session_state.white_color_reference = None
        st.session_state.color_sample_target = None
        st.success(f"New game created: {st.session_state.game.game_id}")
    game = st.session_state.game
    if game:
        st.success(f"Current game: **{game.game_id}** (status: {game.status})")
        st.caption(f"Folder: {config.get_game_dir(game.game_id)}")
    st.caption("Every game gets a unique ID (game_001, game_002, ...). Previous data is never overwritten.")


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
    if st.button("Detect Cameras"):
        stop_camera_activity()
        with st.spinner("Testing camera indices 0-4 (each camera is released again immediately)..."):
            entries = st.session_state.scan_results = scan_cameras()
        working = [e.index for e in entries if e.frame_ok]
        if st.session_state.get("camera_select_index") not in [e.index for e in entries]:
            # keep the camera the user already selected; only choose one when there is no valid choice yet
            st.session_state.camera_select_index = working[0] if working else entries[0].index
        st.session_state.camera_status = "Not tested"
    scan = st.session_state.scan_results
    if scan is None:
        st.caption("Press 'Detect Cameras' to test which camera indices really deliver frames, "
                   "or enter an index manually.")
        st.number_input("Camera index (manual)", min_value=0, max_value=10, key="camera_manual_index")
        return
    st.dataframe(_scan_table(scan), use_container_width=True)
    st.caption("A device is only listed as 'Frame received' if a real frame was captured. "
               "OpenCV does not report reliable device names, so no names are shown.")
    st.selectbox(
        "Select Camera", [e.index for e in scan], key="camera_select_index",
        format_func=lambda i: f"Camera {i} \u2014 {next(e.status for e in scan if e.index == i)}",
    )


def _select_url_camera() -> None:
    st.text_input("Camera URL", key="camera_url",
                  placeholder="http://<address>:<port>/video",
                  help="Works only if your phone camera app provides a network (MJPEG/RTSP) stream. "
                       "It is treated as working only after a real frame has been received.")


def _camera_selection_panel() -> None:
    st.subheader("Camera Source")
    st.info(PHONE_NOTE)
    st.radio("Camera source type", [SOURCE_KIND_INDEX, SOURCE_KIND_URL], key="camera_kind", horizontal=True)
    if st.session_state.camera_kind == SOURCE_KIND_URL:
        _select_url_camera()
    else:
        _select_index_camera()
    source = selected_source()
    if source is not None:
        names = [AUTO_BACKEND] + [b.name for b in candidate_backends(source)]
        st.selectbox("Backend (advanced)", names, key="camera_backend_choice")
        st.markdown(f"**Selected camera:** {source} \u00a0|\u00a0 **Source type:** {source_kind(source)} "
                    f"\u00a0|\u00a0 **Status:** {st.session_state.camera_status}")


def _camera_buttons() -> None:
    test_col, start_col, stop_col, capture_col = st.columns(4)
    if test_col.button(
    "Test Selected Camera",
    on_click=stop_camera_activity,
    type="primary",
    use_container_width=True,
):
        _test_selected_camera()
    start_col.button("Start Preview", on_click=lambda: st.session_state.update(preview_active=True, live_active=False))
    stop_col.button("Stop Camera", on_click=stop_camera_activity)
    capture_col.button("Capture Board Frame",
                       on_click=lambda: st.session_state.update(preview_active=False, live_active=False,
                                                               capture_request=True))


def _test_selected_camera() -> None:
    manager = build_manager()
    if manager is None:
        return
    with st.spinner("Waiting for a frame from the selected camera..."):
        frame = manager.capture_once()
    if frame is None:
        st.session_state.camera_status = "No frame received"
        st.error(manager.last_error)
        return
    st.session_state.camera_status = f"Connected ({manager.backend_name})"
    st.success(f"A real frame was received ({frame.shape[1]}x{frame.shape[0]}, {manager.backend_name}).")
    st.image(frame, channels="BGR", width=480, caption="Test frame (the camera has been released again)")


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
    st.session_state.frame = frame
    st.session_state.frame_source = f"camera {manager.source} ({manager.backend_name})"
    st.session_state.camera_status = f"Connected ({manager.backend_name})"
    st.session_state.calibration = None
    st.session_state.pipeline = None
    st.success("Board frame captured successfully.")


def _run_preview() -> None:
    """Live preview. The camera is ALWAYS released in the finally block."""
    manager = build_manager()
    if manager is None:
        st.session_state.preview_active = False
        return
    status, holder = st.empty(), st.empty()
    try:
        status.info("Starting the camera...")
        if not manager.start():
            st.session_state.camera_status = "No frame received"
            status.error(manager.last_error)
            return
        st.session_state.camera_status = f"Connected ({manager.backend_name})"
        status.success(f"Preview running on camera {manager.source} ({manager.backend_name}). "
                       "Press 'Stop Camera' to end it.")
        for _ in range(PREVIEW_MAX_FRAMES):
            frame = manager.read_frame()
            if frame is None:
                status.error(manager.last_error)
                break
            holder.image(frame, channels="BGR", width=640)
            time.sleep(0.03)
        else:
            status.info("Preview time limit reached. Press 'Start Preview' to continue.")
    finally:
        manager.release()
        try:
            st.session_state.preview_active = False
        except Exception:
            pass


def _upload_controls() -> None:
    st.subheader("Upload Frame / Image")
    uploaded = st.file_uploader("Upload a screenshot or photo of the digital board (JPG/PNG)",
                                type=["jpg", "jpeg", "png"])
    if uploaded is not None and st.button("Use uploaded image"):
        image = decode_upload(uploaded)
        if image is None:
            st.error("The image could not be read.")
        else:
            st.session_state.frame = image
            st.session_state.frame_source = f"uploaded file ({uploaded.name})"
            st.session_state.calibration = None
            st.session_state.pipeline = None
            st.success("Image loaded.")


def _captured_frame_panel() -> None:
    frame = st.session_state.frame
    if frame is None:
        st.info("No board frame yet. Capture one from the camera or upload an image.")
        return
    st.subheader("Current Board Frame")
    st.image(frame, channels="BGR", width=640,
             caption=f"Source: {st.session_state.frame_source} ({frame.shape[1]}x{frame.shape[0]})")
    save_col, next_col = st.columns(2)
    if save_col.button("Save Board Frame"):
        if need_game():
            path = save_board_frame(frame, st.session_state.game.game_id)
            st.success(f"Saved: {path}")
    next_col.button("Continue to Calibration", on_click=lambda: st.session_state.update(page="Calibration"))


def page_camera_board() -> None:
    page_heading("Camera & board setup", "Choose a video source, verify frame delivery, and capture the board view.")
    _camera_selection_panel()
    _camera_buttons()
    st.subheader("Camera controls")
    _handle_capture_request()
    _upload_controls()
    _captured_frame_panel()
    if st.session_state.preview_active:  # last on purpose: this loop runs until stopped
        _run_preview()


def _apply_calibration(frame: np.ndarray, corners: list) -> None:
    game = st.session_state.game
    try:
        ordered = validate_corners(corners, frame.shape)
        calibration = compute_calibration(ordered, BOARD_VIEW_SIZE)
    except ValueError as error:
        st.error(f"Calibration failed: {error}")
        return
    save_board_frame(frame, game.game_id)
    save_corners(game.game_id, ordered)
    save_image(calibration.warp(frame), board_calibrated_path(game.game_id))
    st.session_state.calibration = calibration
    st.session_state.pipeline = FairStrikePipeline(
        calibration, game, firestore=st.session_state.firestore,
        queen_color_reference=st.session_state.queen_color_reference,
        striker_color_reference=st.session_state.striker_color_reference,
        black_color_reference=st.session_state.black_color_reference,
        white_color_reference=st.session_state.white_color_reference,
    )
    st.success("Calibration completed and saved.")


CALIBRATION_DISPLAY_WIDTH = 800  # the board image is shown this wide; clicks are converted back to the real frame size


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


def _show_detection_check(board: np.ndarray, title: str) -> None:
    """Run the detectors on the CALIBRATED BOARD ONLY (read-only, nothing is saved, no thresholds change)."""
    from src.board.click_calibration import detect_on_calibrated_board

    check = detect_on_calibrated_board(
        board, st.session_state.queen_color_reference, st.session_state.striker_color_reference,
        st.session_state.black_color_reference, st.session_state.white_color_reference,
    )
    st.image(check.annotated, channels="BGR", caption=f"Detection on the calibrated board ({title}, {board.shape[1]} x {board.shape[0]})")
    names = {"coin_black": "black coins", "coin_white": "white coins", "queen": "queens"}
    found = ", ".join(f"{check.counts.get(k, 0)} {label}" for k, label in names.items())
    st.write(f"**Striker:** {'found' if check.striker else 'not found'}  |  **Coins:** {found}")
    for message in check.warnings:
        st.warning(message)
    st.caption("This check only shows what the detectors see on the calibrated board. It does not change any setting.")


def _arm_color_sample(target: str) -> None:
    """Button callback: arm the image click for one object type."""
    st.session_state.color_sample_target = target
    st.session_state.color_sample_signature = None
    st.session_state.color_sample_version += 1


def _color_sampling_controls(board: np.ndarray) -> None:
    """Let the user sample all three coin colors and the striker from the calibrated image."""
    from PIL import Image
    from streamlit_image_coordinates import streamlit_image_coordinates
    from src.board.click_calibration import click_signature, click_to_frame_point

    st.subheader("Adapt object colors for this board")
    st.caption("Select one sample of each object. Click the CENTER of the actual coin, away from its outline.")
    labels = (("queen", "Queen"), ("black", "Black coin"),
              ("white", "White coin"), ("striker", "Striker"))
    columns = st.columns(4)
    for column, (target_name, label) in zip(columns, labels):
        column.button(
            f"Choose {label} color", key=f"choose_{target_name}_sample",
            on_click=_arm_color_sample, args=(target_name,),
        )

    target = st.session_state.color_sample_target
    if target:
        st.info(f"Ab calibrated board image mein {target} ke beech par click karo.")
        rgb = cv2.cvtColor(board, cv2.COLOR_BGR2RGB)
        click = streamlit_image_coordinates(
            Image.fromarray(rgb), width=500,
            key=f"object_color_{target}_{st.session_state.color_sample_version}",
        )
        signature = click_signature(click)
        if signature is not None and signature != st.session_state.color_sample_signature:
            point = click_to_frame_point(click, board.shape)
            if point is not None:
                reference = sample_color_reference(board, point)
                state_key = f"{target}_color_reference"
                setattr(st.session_state, state_key, reference)
                st.session_state.color_sample_signature = signature
                st.session_state.color_sample_target = None
                if st.session_state.pipeline is not None:
                    setattr(st.session_state.pipeline, state_key, reference)
                st.session_state.color_sample_version += 1
                st.rerun()

    sample_cols = st.columns(4)
    for column, (target_name, label) in zip(sample_cols, labels):
        reference = getattr(st.session_state, f"{target_name}_color_reference")
        if reference:
            hsv_pixel = np.uint8([[[round(reference[0]), round(reference[1]), round(reference[2])]]])
            rgb = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2RGB)[0, 0]
            swatch = f"rgb({int(rgb[0])},{int(rgb[1])},{int(rgb[2])})"
            column.markdown(
                f"<div style='width:20px;height:14px;background:{swatch};border:1px solid white'></div>"
                f"{label}: ready", unsafe_allow_html=True,
            )
        else:
            column.caption(f"{label}: not set")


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
    _color_sampling_controls(board)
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


def page_calibration() -> None:
    page_heading("Board calibration", "Select the board corners so frames can be transformed to a top-down view.")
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
        _calibration_diagnostics(frame, calibration)


def _manual_striker_inputs() -> "Detection | None":
    if not st.checkbox("Manual striker fallback (used only when automatic detection fails)"):
        return None
    c1, c2, c3 = st.columns(3)
    x = c1.number_input("Striker x", value=300.0)
    y = c2.number_input("Striker y", value=520.0)
    r = c3.number_input("Striker radius", value=20.0, min_value=5.0)
    return Detection("striker", (x, y), r, 1.0)


def _show_status(result) -> str:
    counts = {}
    for coin in result.coins:
        counts[coin.kind] = counts.get(coin.kind, 0) + 1
    striker_text = f"found (confidence {result.striker.confidence})" if result.striker else "not found"
    return f"**Striker:** {striker_text}  |  **Coins:** {counts or 'none'}  |  **Shot state:** {result.state}"


def _run_live(pipeline: FairStrikePipeline, max_frames: int) -> None:
    """Live detection on the real camera. The camera is ALWAYS released in the finally block."""
    manager = build_manager()
    if manager is None:
        st.session_state.live_active = False
        return
    status, image_holder, info_holder = st.empty(), st.empty(), st.empty()
    try:
        if not manager.start():
            status.error(manager.last_error)
            return
        status.success(f"Live detection running on camera {manager.source} ({manager.backend_name}). "
                       "Press 'Stop Camera' to end it.")
        for _ in range(max_frames):
            frame = manager.read_frame()
            if frame is None:
                status.error(manager.last_error)
                break
            result = pipeline.process_frame(frame)
            image_holder.image(result.annotated, channels="BGR", width=600)
            info_holder.markdown(_show_status(result))
            if result.shot is not None:
                st.session_state.last_result = result
                st.toast(f"Shot {result.shot.shot_number}: {result.verdict.result if result.verdict else '-'}")
        else:
            status.info("Frame limit reached.")
    finally:
        manager.release()
        try:
            st.session_state.live_active = False
        except Exception:
            pass


def page_live_detection() -> None:
    page_heading("Live detection", "Run the calibrated vision pipeline and inspect the current board state.")
    if not need_pipeline():
        return
    pipeline = st.session_state.pipeline
    pipeline.manual_striker = _manual_striker_inputs()
    max_frames = st.slider("Number of frames to process", 10, 600, 150)
    reset_col, start_col, stop_col, frame_col = st.columns(4)
    if reset_col.button("Reset tracker and shot detector"):
        pipeline.tracker.reset()
        pipeline.shot_detector.reset()
        st.info("Tracker and shot detector were reset.")
    start_col.button("Start Live Detection",
                     on_click=lambda: st.session_state.update(live_active=True, preview_active=False))
    stop_col.button("Stop Camera", on_click=stop_camera_activity, key="live_stop")
    if frame_col.button("Analyze current frame only") and st.session_state.frame is not None:
        result = pipeline.process_frame(st.session_state.frame)
        st.image(result.annotated, channels="BGR", width=600)
        st.markdown(_show_status(result))
    st.caption("Live detection uses the selected camera and the saved calibration. On a slow laptop use fewer frames. "
               "Detection is a prototype and not perfect.")
    if st.session_state.live_active:  # last on purpose: runs until stopped
        _run_live(pipeline, max_frames)


def page_shot_result() -> None:
    page_heading("Shot results", "Review the latest completed shot and the shots recorded in this match.")
    result = st.session_state.last_result
    if result is None or result.shot is None:
        st.info("No shot has been completed yet.")
    else:
        st.write(f"**Shot {result.shot.shot_number}** \u2013 status: {result.shot.status}")
        st.json(result.shot.to_dict())
    game = st.session_state.game
    if game and game.shots:
        st.subheader("All shots of this game")
        st.dataframe(game.shots)


def page_foul_result() -> None:
    page_heading("Rule review", "Inspect the latest VALID / FOUL verdict and the prototype rules behind it.")
    result = st.session_state.last_result
    if result is None or result.verdict is None:
        st.info("No result yet.")
    else:
        verdict = result.verdict
        (st.error if verdict.is_foul else st.success)(f"Shot {result.shot.shot_number}: {verdict.result}")
        st.dataframe([{"Rule": o.rule_id, "Name": o.name, "Status": o.status, "Reason": o.message,
                       "Evidence": str(o.evidence)} for o in verdict.outcomes])
        with st.expander("Rule limitations (how reliable is each rule?)"):
            for o in verdict.outcomes:
                st.markdown(f"**{o.rule_id} {o.name}:** {o.limitation}")
    with st.expander("Implemented prototype rules"):
        for rule in RuleEngine().rules:
            st.markdown(f"**{rule.rule_id} \u2013 {rule.name}**: {rule.description}  \n_Limitation:_ {rule.limitation}")
        st.caption("These are prototype rules, not a claim of covering the official carrom rules.")


def page_evidence() -> None:
    page_heading("Evidence", "Review images saved by the system for the current match.")
    game = st.session_state.game
    if game is None:
        st.info("No game has been started.")
        return
    files = list_evidence(game.game_id)
    if not files:
        st.info("This game has no evidence images yet (they are saved when a foul is detected).")
    for path in files:
        st.image(str(path), caption=path.name)


def _history_tables(record) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Shots", len(record.shots))
    c2.metric("Fouls", len(record.fouls))
    c3.metric("Status", record.status)
    if record.shots:
        st.subheader("Shots")
        st.dataframe(record.shots)
    if record.fouls:
        st.subheader("Fouls")
        st.dataframe(record.fouls)


def _firebase_controls(record) -> None:
    firestore = st.session_state.firestore
    st.subheader("Firebase / Firestore integration")
    st.caption("Live connection needs your Firebase project ID and service-account file. Local game history is always saved.")
    st.write(f"Firebase: {firestore.status_label}")
    st.caption(firestore.status_message)
    if st.button("Connect to Firebase"):
        firestore.connect()
        st.info(firestore.status_message)
    if st.button("Upload this game to Firestore"):
        ok, message = firestore.upload_game(record)
        (st.success if ok else st.warning)(message)


def page_game_history() -> None:
    page_heading("Match history", "Browse locally saved match records and optionally sync one to Firestore.")
    game_ids = list_game_ids()
    if not game_ids:
        st.info("There are no saved games yet.")
        return
    selected = st.selectbox("Select a game", list(reversed(game_ids)))
    record = load_game(selected)
    if record is None:
        st.error("The game file could not be read.")
        return
    _history_tables(record)
    _firebase_controls(record)


def page_settings_about() -> None:
    page_heading("Settings & project", "Review the active configuration, project scope, and known limitations.")
    st.subheader("Current configuration")
    st.write({
        "Default camera index (from .env, a default only)": config.CAMERA_INDEX,
        "Firebase": st.session_state.firestore.status_label,
        "Firestore collection": config.FIRESTORE_COLLECTION,
        "Games folder": str(config.GAMES_DIR),
    })
    st.subheader("About")
    st.markdown(
        "FairStrike is a final-year B.Tech CSE prototype that uses classical computer vision (OpenCV) to "
        "detect the board, striker and coins, track them, detect shots and apply a small set of prototype rules."
    )
    st.info(HONESTY_NOTE)
    st.subheader("Limitations")
    st.markdown(
        "- Real-world accuracy is not guaranteed and has not been measured.\n"
        "- Phone camera testing depends on Windows/DroidCam compatibility with OpenCV.\n"
        "- Lighting, camera angle, glare and occlusion can affect detection.\n"
        "- Only a few prototype foul rules are implemented."
    )


PAGE_FUNCTIONS = {
    "Home": page_home, "Start Game": page_start_game, "Camera/Board": page_camera_board,
    "Calibration": page_calibration, "Live Detection": page_live_detection,
    "Shot Result": page_shot_result, "Foul Result": page_foul_result,
    "Evidence": page_evidence, "Game History": page_game_history, "Settings/About": page_settings_about,
}


def main() -> None:
    st.set_page_config(page_title="FairStrike", layout="wide")
    apply_theme()
    init_state()
    page = render_sidebar()
    if page not in ("Camera/Board", "Live Detection"):
        stop_camera_activity()  # leaving the camera pages stops any preview or live run
    PAGE_FUNCTIONS[page]()


if __name__ == "__main__":
    main()
