"""
UNIT / INTEGRATION TEST (synthetic): WorkerCamera runs the camera in a separate process.
Uses fake worker scripts and a generated video file. No real camera is needed, and these tests do NOT prove that
a real DroidCam works.
"""

import textwrap
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.camera.worker_camera import WorkerCamera

FAKE_HEADER = textwrap.dedent("""
    import argparse, os, sys, time
    from pathlib import Path
    import cv2, numpy as np
    parser = argparse.ArgumentParser()
    parser.add_argument("--index"); parser.add_argument("--backend"); parser.add_argument("--out")
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
""")

GOOD_WORKER = FAKE_HEADER + textwrap.dedent("""
    n = 0
    while not (out / "stop").exists():
        n += 1
        value = 10 if n <= 8 else 200          # like DroidCam: placeholder picture first, live picture later
        ok, buffer = cv2.imencode(".jpg", np.full((240, 320, 3), value, np.uint8))
        (out / "latest.tmp").write_bytes(buffer.tobytes())
        for _ in range(20):
            try:
                os.replace(out / "latest.tmp", out / "latest.jpg"); break
            except PermissionError:
                time.sleep(0.005)
        time.sleep(0.02)
""")

CRASH_WORKER = FAKE_HEADER + 'print("WORKER: simulated crash", file=sys.stderr); sys.exit(2)\n'
SILENT_WORKER = FAKE_HEADER + "time.sleep(60)\n"


def script(tmp_path, name, code):
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    return path


def camera(tmp_path, code, **kwargs):
    settings = dict(startup_timeout=10.0, settle_seconds=0.4, restart_pause=0.0,
                    worker_script=script(tmp_path, "fake_worker.py", code))
    settings.update(kwargs)
    return WorkerCamera(1, **settings)


def test_start_returns_the_live_picture_not_the_placeholder(tmp_path):
    cam = camera(tmp_path, GOOD_WORKER)
    assert cam.start() is True
    frame = cam.read_frame()
    assert frame is not None and int(frame.mean()) == 200   # live picture
    assert int(cam.first_frame.mean()) == 10                # the first frame was the placeholder
    cam.release()


def test_release_stops_the_child_process_and_removes_the_temp_folder(tmp_path):
    cam = camera(tmp_path, GOOD_WORKER)
    assert cam.start()
    proc, folder = cam._proc, cam._dir
    assert cam.is_running and folder.exists()
    cam.release()
    cam.release()  # twice is safe
    assert proc.poll() is not None and not folder.exists() and not cam.is_running


def test_capture_once_returns_a_live_frame_and_always_releases(tmp_path):
    cam = camera(tmp_path, GOOD_WORKER)
    frame = cam.capture_once()
    assert frame is not None and int(frame.mean()) == 200
    assert not cam.is_running and cam._proc is None


def test_read_frame_gives_new_frames_one_after_another(tmp_path):
    cam = camera(tmp_path, GOOD_WORKER)
    assert cam.start()
    assert cam.read_frame() is not None and cam.read_frame() is not None
    assert cam.frames_read == 2
    cam.release()


def test_a_crashing_worker_gives_an_honest_error_with_its_message(tmp_path):
    cam = camera(tmp_path, CRASH_WORKER)
    assert cam.start() is False
    assert "simulated crash" in cam.last_error and "Windows Camera app" in cam.last_error
    assert cam._proc is None and cam._dir is None


def test_a_worker_that_never_delivers_is_stopped_after_the_timeout(tmp_path):
    cam = camera(tmp_path, SILENT_WORKER, startup_timeout=1.0)
    assert cam.start() is False
    assert "No frame arrived" in cam.last_error
    assert cam._proc is None  # the silent child was terminated, the camera is free


def test_read_frame_before_start_is_a_clear_error(tmp_path):
    cam = camera(tmp_path, GOOD_WORKER)
    assert cam.read_frame() is None and "not running" in cam.last_error


def test_real_worker_with_a_camera_index_that_does_not_exist_fails_cleanly():
    cam = WorkerCamera(98, startup_timeout=10.0, settle_seconds=0.1, restart_pause=0.0)
    assert cam.start() is False
    assert "could not open" in cam.last_error
    assert cam._proc is None


def test_real_worker_reads_a_video_file_end_to_end(tmp_path):
    video = tmp_path / "board.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write a test video")
    for i in range(40):
        writer.write(np.full((240, 320, 3), 100 + i, np.uint8))
    writer.release()
    cam = WorkerCamera(str(video), loop=True, startup_timeout=10.0, settle_seconds=0.3, restart_pause=0.0)
    assert cam.start() is True
    frame = cam.read_frame()
    assert frame is not None and frame.shape == (240, 320, 3)
    cam.release()
    assert not cam.is_running


# ---------------------------------------------------------------- Streamlit wiring (fake WorkerCamera)
def test_streamlit_uses_the_worker_with_the_selected_index_and_backend(monkeypatch, tmp_path):
    import numpy as np
    from streamlit.testing.v1 import AppTest

    from src import config
    import src.camera.worker_camera as worker_module
    from src.game_manager import create_game

    created = []

    class FakeWorker:
        def __init__(self, source, backend=None, **kwargs):
            self.source, self.backend, self.backend_name = source, backend, "Media Foundation (MSMF)"
            self.last_error = ""
            created.append((source, getattr(backend, "name", None)))

        def capture_once(self):
            return np.full((480, 640, 3), 123, np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(config, "GAMES_DIR", tmp_path)
    monkeypatch.setenv("FAIRSTRIKE_CAMERA_MODE", "worker")
    monkeypatch.setattr(worker_module, "WorkerCamera", FakeWorker)
    app_path = str(Path(__file__).resolve().parents[1] / "src" / "app" / "streamlit_app.py")
    app = AppTest.from_file(app_path, default_timeout=30)
    app.run()
    app.session_state["game"] = create_game(tmp_path, player1_name="P1", player2_name="P2")
    app.sidebar.radio[0].set_value("Live Detection").run()
    app.session_state.camera_manual_index = 1
    app.run()
    next(b for b in app.button if b.label == "🔌 Test Video Stream").click().run()
    from src.camera.worker_camera import default_worker_backend

    assert created and created[0][0] == 1                       # the selected index, not 0
    assert created[0][1] == default_worker_backend().name       # MSMF on Windows, OpenCV default elsewhere
    assert any("real frame" in s.value for s in app.success)
