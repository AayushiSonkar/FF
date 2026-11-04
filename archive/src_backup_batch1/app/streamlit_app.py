"""
FairStrike - streamlit_app.py
Streamlit user interface (MVP dashboard).

Run from the project root:  python -m streamlit run src/app/streamlit_app.py

Importing this module does not open a camera or contact Firebase.
All such work happens inside main(), after the user presses a button.

Camera safety: a camera is opened only inside a try/finally block (preview, live detection,
single capture, test) and is always released again. No camera handle is kept between reruns.
"""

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
    select_corners_with_mouse,
)  # noqa: E402
from src.camera.camera_manager import (  # noqa: E402
    SOURCE_KIND_INDEX,
    SOURCE_KIND_URL,
    CameraManager,
    parse_source,
    scan_cameras,
    source_kind,
)
from src.camera.phone_camera import candidate_backends  # noqa: E402
from src.evidence.evidence_manager import list_evidence  # noqa: E402
from src.firebase.firestore_manager import FirestoreManager  # noqa: E402
from src.game_manager import create_game, list_game_ids, load_game  # noqa: E402
from src.objects.detection_common import Detection  # noqa: E402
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


def build_manager() -> "CameraManager | None":
    source = selected_source()
    if source is None:
        st.error("Please enter a camera URL first.")
        return None
    return CameraManager(source, backend=selected_backend(source))


# ------------------------------------------------------------------ sidebar
def render_sidebar() -> str:
    st.sidebar.title("FairStrike")
    page = st.sidebar.radio("Section", PAGES, key="page")
    game = st.session_state.game
    source = selected_source()
    st.sidebar.markdown(f"**Game:** {game.game_id if game else 'No game started'}")
    st.sidebar.markdown(f"**Camera:** {source if source is not None else 'not selected'} ({st.session_state.camera_status})")
    st.sidebar.markdown(f"**Calibration:** {'done' if st.session_state.calibration else 'pending'}")
    st.sidebar.markdown(f"**Firebase:** {st.session_state.firestore.status_label}")
    st.sidebar.caption(HONESTY_NOTE)
    return page


# ------------------------------------------------------------------ pages
def page_home() -> None:
    st.title("FairStrike")
    st.subheader("AI-Powered Real-Time Carrom Umpiring & Foul Detection System")
    st.info(HONESTY_NOTE)
    st.markdown(
        "**Pipeline:** Camera \u2192 Frame capture \u2192 Board detection \u2192 Perspective calibration \u2192 "
        "Striker and coin detection \u2192 Tracking \u2192 Shot detection \u2192 Rule check \u2192 VALID / FOUL \u2192 "
        "Evidence \u2192 Game history \u2192 Firestore (optional)."
    )
    st.markdown(
        "**How to use:** 1) Start Game  2) Camera/Board  3) Calibration  4) Live Detection  "
        "5) Shot Result, Foul Result, Evidence and Game History."
    )
    st.caption("This is a prototype, not a production-grade umpiring system. Detection is not perfect.")


def page_start_game() -> None:
    st.header("Start Game")
    if st.button("Start a new game"):
        stop_camera_activity()
        st.session_state.game = create_game()
        st.session_state.pipeline = None
        st.session_state.last_result = None
        st.success(f"New game created: {st.session_state.game.game_id}")
    game = st.session_state.game
    if game:
        st.write(f"Current game: **{game.game_id}** (status: {game.status})")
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
    if test_col.button("Test Selected Camera", on_click=stop_camera_activity):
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
    st.header("Camera / Board")
    _camera_selection_panel()
    _camera_buttons()
    _handle_capture_request()
    _upload_controls()
    _captured_frame_panel()
    if st.session_state.preview_active:  # last on purpose: this loop runs until stopped
        _run_preview()


def _default_corners(frame: np.ndarray) -> list:
    saved = st.session_state.corner_defaults
    if saved:
        return saved
    h, w = frame.shape[:2]
    return [[w * 0.15, h * 0.15], [w * 0.85, h * 0.15], [w * 0.85, h * 0.85], [w * 0.15, h * 0.85]]


def _corner_inputs(frame: np.ndarray) -> list:
    defaults = _default_corners(frame)
    version = st.session_state.corner_version
    names = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
    corners = []
    for i, name in enumerate(names):
        c1, c2 = st.columns(2)
        x = c1.number_input(f"{name} x", value=float(defaults[i][0]), key=f"c{version}_{i}_x")
        y = c2.number_input(f"{name} y", value=float(defaults[i][1]), key=f"c{version}_{i}_y")
        corners.append([x, y])
    return corners


def _auto_detect_button(frame: np.ndarray) -> None:
    if st.button("Auto-detect board corners"):
        result = st.session_state.detection = detect_board(frame)
        st.session_state.detection_notice = f"{result.message} (method: {result.method}, score: {result.confidence})"
        if result.found:
            st.session_state.corner_defaults = result.corners.tolist()
            st.session_state.corner_version += 1
            st.rerun()
    detection = st.session_state.detection
    if detection is not None and st.session_state.detection_notice:
        (st.success if detection.found else st.warning)(st.session_state.detection_notice)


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
    st.session_state.pipeline = FairStrikePipeline(calibration, game, firestore=st.session_state.firestore)
    st.success("Calibration completed and saved.")


def page_calibration() -> None:
    st.header("Calibration")
    if not need_game():
        return
    frame = st.session_state.frame
    if frame is None:
        st.warning("Please capture or upload a board frame first (Camera/Board page).")
        return
    st.caption("Check the 4 board corners (pixel coordinates). If automatic detection fails, enter them manually.")
    _auto_detect_button(frame)
    corners = _corner_inputs(frame)
    left, right = st.columns(2)
    try:
        left.image(draw_corners_preview(frame, corners), channels="BGR", caption="Original frame with selected corners")
    except Exception:
        left.error("The preview could not be drawn. Please check the corners.")
    if st.button("Apply calibration"):
        _apply_calibration(frame, corners)
    calibration = st.session_state.calibration
    if calibration is not None:
        right.image(calibration.warp(frame), channels="BGR", caption="Calibrated (top-down) board view")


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
    st.header("Live Detection")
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
    st.header("Shot Result")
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
    st.header("Foul Result")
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
    st.header("Evidence")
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
    st.subheader("Firebase / Firestore (optional)")
    st.write(f"Firebase: {firestore.status_label}")
    st.caption(firestore.status_message)
    if st.button("Connect to Firebase"):
        firestore.connect()
        st.info(firestore.status_message)
    if st.button("Upload this game to Firestore"):
        ok, message = firestore.upload_game(record)
        (st.success if ok else st.warning)(message)


def page_game_history() -> None:
    st.header("Game History")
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
    st.header("Settings / About")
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
    init_state()
    page = render_sidebar()
    if page not in ("Camera/Board", "Live Detection"):
        stop_camera_activity()  # leaving the camera pages stops any preview or live run
    PAGE_FUNCTIONS[page]()


if __name__ == "__main__":
    main()
