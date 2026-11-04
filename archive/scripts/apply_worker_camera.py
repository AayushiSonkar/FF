"""
apply_worker_camera.py  -  one-off helper (delete it afterwards).

WHAT IT DOES
  The phone camera (Camera 1) is opened in a SEPARATE PROCESS that uses plain OpenCV, the same simple code that
  already worked in the standalone probe. Streamlit only reads the newest frame from a temporary file, so a
  camera that hangs cannot freeze the app, and Stop kills the process, which frees the camera for sure.
  Test Selected Camera, Start Preview, Capture Board Frame and Live Detection all use it.
  Set FAIRSTRIKE_CAMERA_MODE=inprocess to go back to the old in-process camera.

CHANGES (everything is checked in memory first; if anything is not found NOTHING is written)
  NEW  src/camera/worker_camera.py        the worker (new file)
  NEW  tests/test_worker_camera.py        tests (fake worker scripts + a generated video file, no real camera)
  EDIT src/app/streamlit_app.py           1 import line + a small build_manager() wrapper (old one is kept)
  EDIT tests/conftest.py                  makes the older UI tests use the fake in-process camera
  Backups: streamlit_app.py.backup3 and conftest.py.backup3
  At the end it runs:  python -m py_compile <4 files>   and   python -m pytest -q tests/test_worker_camera.py tests/test_app.py

Run from the project root, .venv active:   python apply_worker_camera.py
"""

import re
import subprocess
import sys
from pathlib import Path

WORKER = Path("src/camera/worker_camera.py")
TESTS = Path("tests/test_worker_camera.py")
APP = Path("src/app/streamlit_app.py")
CONFTEST = Path("tests/conftest.py")

WORKER_CODE = r'''"""
FairStrike - worker_camera.py
Runs the camera in a SEPARATE PROCESS so that a camera that hangs or fails cannot block or confuse Streamlit.

How it works:
- WorkerCamera starts `python worker_camera.py ...` (this same file) as a child process.
- The child opens the camera with plain OpenCV (the same simple code that already worked in the standalone probe),
  reads frames in a loop and writes the newest frame to a temporary folder (latest.jpg).
- WorkerCamera reads that file. It offers the same methods as CameraManager:
  start(), read_frame(), capture_once(), release(), is_running, source, backend_name, first_frame, last_error.
- release() ends the child process, which frees the camera at operating-system level, even if OpenCV was stuck.

It never reports success without a real frame, and it waits `settle_seconds` after the first frame so that a
placeholder picture of a virtual camera ("Start DroidCam") is skipped.
Set the environment variable FAIRSTRIKE_CAMERA_MODE=inprocess to switch back to the old in-process camera.
"""

import os

# Same OpenCV option FairStrike uses elsewhere. It must be set BEFORE OpenCV is imported (also in the child process).
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import argparse  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable, Dict, Optional, Union  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

Source = Union[int, str]
WORKER_SCRIPT = Path(__file__).resolve()
RESTART_PAUSE_SECONDS = 1.5       # a released camera is not restarted sooner than this
HEARTBEAT_TIMEOUT_SECONDS = 20.0  # the child stops itself if the app stops touching the "alive" file
HINT = (
    "Close other apps that may be using the camera (for example the Windows Camera app or a browser tab), "
    "make sure the phone camera app/client is connected and started, then try again."
)
_last_release_at: Dict[Source, float] = {}


def use_worker() -> bool:
    """True unless FAIRSTRIKE_CAMERA_MODE=inprocess is set."""
    return os.environ.get("FAIRSTRIKE_CAMERA_MODE", "worker").strip().lower() != "inprocess"


def default_worker_backend():
    """Media Foundation on Windows (the combination that worked in the standalone tests), else OpenCV default."""
    from src.camera.phone_camera import BACKEND_DEFAULT, BACKEND_MSMF

    return BACKEND_MSMF if os.name == "nt" else BACKEND_DEFAULT


def _backend_arg(backend) -> str:
    api = getattr(backend, "api", None)
    if api == cv2.CAP_MSMF:
        return "msmf"
    if api == cv2.CAP_DSHOW:
        return "directshow"
    return "default"


class WorkerCamera:
    """Camera running in a child process. Same interface as CameraManager."""

    def __init__(
        self,
        source: Source,
        backend=None,
        startup_timeout: float = 15.0,
        settle_seconds: float = 2.0,
        worker_script: Optional[Path] = None,
        loop: bool = False,
        restart_pause: float = RESTART_PAUSE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.source: Source = int(source) if isinstance(source, str) and source.isdigit() else source
        self._backend = backend if backend is not None else default_worker_backend()
        self._startup_timeout = startup_timeout
        self._settle_seconds = settle_seconds
        self._script = Path(worker_script) if worker_script else WORKER_SCRIPT
        self._loop = loop
        self._restart_pause = restart_pause
        self._clock, self._sleep = clock, sleep
        self.backend_name = ""
        self.first_frame: Optional[np.ndarray] = None
        self.last_error = ""
        self.frames_read = 0
        self._proc: Optional[subprocess.Popen] = None
        self._dir: Optional[Path] = None
        self._log = None
        self._last_mtime: Optional[int] = None
        self._last_beat = 0.0

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # ------------------------------------------------------------------ helpers
    def _beat(self) -> None:
        """Tell the child that the app is still alive (it stops itself otherwise)."""
        if self._dir is not None and self._clock() - self._last_beat > 1.0:
            self._last_beat = self._clock()
            try:
                os.utime(self._dir / "alive", None)
            except OSError:
                pass

    def _load_latest(self) -> Optional[np.ndarray]:
        path = self._dir / "latest.jpg"
        try:
            mtime = path.stat().st_mtime_ns
            data = path.read_bytes()
        except OSError:
            return None
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        self._last_mtime = mtime
        return frame

    def _failure_message(self, reason: str) -> str:
        tail = ""
        try:
            tail = (self._dir / "worker.log").read_text(errors="replace").strip()[-500:]
        except OSError:
            pass
        detail = f" Camera worker output: {tail}" if tail else ""
        return f"{reason} (source '{self.source}').{detail} {HINT}"

    # ------------------------------------------------------------------ public interface
    def start(self) -> bool:
        """Start the child process. True ONLY if a real frame arrived and the stream had time to settle."""
        self.release()
        last = _last_release_at.get(self.source)
        if last is not None and self._restart_pause > 0:
            remaining = self._restart_pause - (self._clock() - last)
            if remaining > 0:
                self._sleep(remaining)
        self._dir = Path(tempfile.mkdtemp(prefix="fairstrike_cam_"))
        (self._dir / "alive").write_text("1")
        command = [sys.executable, str(self._script), "--index", str(self.source),
                   "--backend", _backend_arg(self._backend), "--out", str(self._dir)]
        if self._loop:
            command.append("--loop")
        try:
            self._log = open(self._dir / "worker.log", "wb")
            self._proc = subprocess.Popen(command, stdout=self._log, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, cwd=str(self._dir),
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as error:
            self.last_error = f"The camera worker could not be started ({type(error).__name__})."
            self.release()
            return False

        started, first = self._clock(), None
        while self._clock() - started < self._startup_timeout:
            first = self._load_latest()
            if first is not None or not self.is_running:
                break
            self._beat()
            self._sleep(0.05)
        if first is None:
            reason = ("The camera worker stopped before delivering a frame" if not self.is_running
                      else f"No frame arrived within {self._startup_timeout:.0f} s")
            self.last_error = self._failure_message(reason)
            self.release()
            return False

        settle_end = self._clock() + self._settle_seconds
        while self._clock() < settle_end and self.is_running:  # skip a placeholder picture such as "Start DroidCam"
            self._beat()
            self._sleep(0.05)
        self.first_frame = first
        self.backend_name = getattr(self._backend, "name", "OpenCV default")
        self.last_error = ""
        return True

    def read_frame(self) -> Optional[np.ndarray]:
        """The newest frame that is newer than the previous one, or None (with last_error set)."""
        if self._proc is None or self._dir is None:
            self.last_error = "The camera is not running."
            return None
        deadline = self._clock() + 1.0
        while True:
            self._beat()
            try:
                changed = (self._dir / "latest.jpg").stat().st_mtime_ns != self._last_mtime
            except OSError:
                changed = False
            if changed:
                frame = self._load_latest()
                if frame is not None:
                    self.frames_read += 1
                    return frame
            if not self.is_running:
                self.last_error = self._failure_message("The camera worker stopped")
                return None
            if self._clock() > deadline:
                self.last_error = "No new frame received from the camera worker (the camera may be disconnected)."
                return None
            self._sleep(0.01)

    def capture_once(self) -> Optional[np.ndarray]:
        """Start, take the latest real frame after the settle time, and release again."""
        try:
            if not self.start():
                return None
            latest = self.read_frame()
            return latest if latest is not None else self.first_frame
        finally:
            self.release()

    def release(self) -> None:
        """End the child process (this frees the camera) and delete the temporary folder. Safe to call twice."""
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
            _last_release_at[self.source] = self._clock()
        if self._log is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def __enter__(self) -> "WorkerCamera":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


# ---------------------------------------------------------------------------------------------- child process
def _publish(out: Path, frame: np.ndarray) -> None:
    """Write the newest frame atomically (temporary file, then replace)."""
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return
    temporary = out / "latest.tmp"
    temporary.write_bytes(buffer.tobytes())
    for _ in range(20):
        try:
            os.replace(temporary, out / "latest.jpg")
            return
        except PermissionError:  # Windows: the reader has the file open for a moment
            time.sleep(0.005)


def _heartbeat_expired(out: Path) -> bool:
    try:
        return time.time() - (out / "alive").stat().st_mtime > HEARTBEAT_TIMEOUT_SECONDS
    except OSError:
        return True


def _worker_main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--backend", default="msmf")
    parser.add_argument("--out", required=True)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out)
    source = int(args.index) if args.index.isdigit() else args.index
    api = {"msmf": cv2.CAP_MSMF, "directshow": cv2.CAP_DSHOW, "default": cv2.CAP_ANY}[args.backend]

    capture = cv2.VideoCapture(source, api)
    if not capture.isOpened():
        print(f"WORKER: could not open camera source {source} with backend {args.backend}", flush=True)
        capture.release()
        return 2
    print(f"WORKER: opened camera source {source} with backend {args.backend}", flush=True)
    failures = 0
    try:
        while not (out / "stop").exists():
            if _heartbeat_expired(out):
                print("WORKER: the app stopped responding, exiting", flush=True)
                break
            ok, frame = capture.read()
            if ok and frame is not None and frame.size:
                failures = 0
                _publish(out, frame)
            else:
                failures += 1
                if args.loop and isinstance(source, str):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # video file used for tests: start again
                elif failures >= 300:
                    print("WORKER: the camera stopped delivering frames, exiting", flush=True)
                    break
                time.sleep(0.02)
            time.sleep(0.005)
    finally:
        capture.release()
    return 0


if __name__ == "__main__":
    sys.exit(_worker_main())
'''

TEST_CODE = r'''"""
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
def test_streamlit_uses_the_worker_with_the_selected_index_and_backend(monkeypatch):
    import numpy as np
    from streamlit.testing.v1 import AppTest

    import src.camera.worker_camera as worker_module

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

    monkeypatch.setenv("FAIRSTRIKE_CAMERA_MODE", "worker")
    monkeypatch.setattr(worker_module, "WorkerCamera", FakeWorker)
    app_path = str(Path(__file__).resolve().parents[1] / "src" / "app" / "streamlit_app.py")
    app = AppTest.from_file(app_path, default_timeout=30)
    app.run()
    app.sidebar.radio[0].set_value("Camera/Board").run()
    app.session_state.camera_manual_index = 1
    app.run()
    next(b for b in app.button if b.label == "Test Selected Camera").click().run()
    from src.camera.worker_camera import default_worker_backend

    assert created and created[0][0] == 1                       # the selected index, not 0
    assert created[0][1] == default_worker_backend().name       # MSMF on Windows, OpenCV default elsewhere
    assert any("real frame" in s.value for s in app.success)
    next(b for b in app.button if b.label == "Capture Board Frame").click().run()
    assert app.session_state.frame is not None and int(app.session_state.frame.mean()) == 123
'''

WRAPPER = """def build_manager():
    \"\"\"The camera for Test, Preview, Capture and Live Detection. A real camera index runs in an isolated worker process.\"\"\"
    source = selected_source()
    if isinstance(source, int) and use_worker():
        choice = st.session_state.get("camera_backend_choice", AUTO_BACKEND)
        options = {b.name: b for b in candidate_backends(source)}
        return WorkerCamera(source, backend=options.get(choice) or default_worker_backend())
    return _build_inprocess_manager()


"""

CONFTEST_ADDITION = """

@pytest.fixture(autouse=True)
def _camera_tests_use_the_in_process_camera(monkeypatch):
    \"\"\"The UI tests use fake in-process cameras. Real worker processes are tested in test_worker_camera.py.\"\"\"
    monkeypatch.setenv("FAIRSTRIKE_CAMERA_MODE", "inprocess")
"""


class PatchError(Exception):
    pass


def patch_app(src):
    if "WorkerCamera" in src:
        raise PatchError("streamlit_app.py already uses WorkerCamera.")
    for name in ("def selected_source(", "AUTO_BACKEND", "candidate_backends", "def build_manager("):
        if name not in src:
            raise PatchError(f"'{name}' not found in streamlit_app.py.")
    if src.count("def build_manager(") != 1:
        raise PatchError("Expected exactly one 'def build_manager(' in streamlit_app.py.")
    m = re.search(r"^from src\.camera\.phone_camera import .*$", src, re.M)
    if not m:
        raise PatchError("'from src.camera.phone_camera import ...' line not found in streamlit_app.py.")
    src = (src[:m.end()]
           + "\nfrom src.camera.worker_camera import WorkerCamera, default_worker_backend, use_worker  # noqa: E402"
           + src[m.end():])
    src = src.replace("def build_manager(", "def _build_inprocess_manager(", 1)
    start = src.index("def _build_inprocess_manager(")
    nxt = re.compile(r"^(?:def |# -{5,})", re.M).search(src, start + 10)
    if not nxt:
        raise PatchError("Could not find the end of build_manager().")
    src = src[:nxt.start()] + WRAPPER + src[nxt.start():]
    compile(src, str(APP), "exec")
    return src


def patch_conftest(src):
    if "_camera_tests_use_the_in_process_camera" in src:
        raise PatchError("conftest.py already contains the camera fixture.")
    if "import pytest" not in src:
        raise PatchError("'import pytest' not found in tests/conftest.py.")
    return src.rstrip("\n") + "\n" + CONFTEST_ADDITION


def main():
    for path in (APP, CONFTEST):
        if not path.is_file():
            sys.exit(f"STOP: {path} not found. Run this from D:\\FairStrike_Final.")
        if path.with_name(path.name + ".backup3").exists():
            sys.exit(f"STOP: {path.name}.backup3 already exists. I will not overwrite a backup.")
    for path in (WORKER, TESTS):
        if path.exists():
            sys.exit(f"STOP: {path} already exists. Nothing was changed.")
    app_text, conftest_text = APP.read_text(encoding="utf-8"), CONFTEST.read_text(encoding="utf-8")
    try:
        new_app, new_conftest = patch_app(app_text), patch_conftest(conftest_text)
        compile(WORKER_CODE, str(WORKER), "exec")
        compile(TEST_CODE, str(TESTS), "exec")
    except (PatchError, SyntaxError) as error:
        print(f"STOP: nothing was changed.\nReason: {error}")
        print("\n--- imports and build_manager() as they are now in streamlit_app.py ---")
        for number, line in enumerate(app_text.splitlines(), 1):
            if line.startswith(("from src.camera", "def build_manager", "def selected_source")):
                print(f"{number}: {line}")
        sys.exit(1)

    APP.with_name(APP.name + ".backup3").write_text(app_text, encoding="utf-8")
    CONFTEST.with_name(CONFTEST.name + ".backup3").write_text(conftest_text, encoding="utf-8")
    WORKER.write_text(WORKER_CODE, encoding="utf-8")
    TESTS.write_text(TEST_CODE, encoding="utf-8")
    APP.write_text(new_app, encoding="utf-8")
    CONFTEST.write_text(new_conftest, encoding="utf-8")
    print("Created: src/camera/worker_camera.py, tests/test_worker_camera.py")
    print("Edited:  src/app/streamlit_app.py, tests/conftest.py   (backups: *.backup3)")
    files = [str(path) for path in (WORKER, TESTS, APP, CONFTEST)]
    print("\nRunning: python -m py_compile " + " ".join(files))
    if subprocess.call([sys.executable, "-m", "py_compile", *files]) != 0:
        sys.exit("STOP: a file does not compile. Restore the *.backup3 files and send me this output.")
    print("OK: all files compile")
    print("\nRunning: python -m pytest -q tests/test_worker_camera.py tests/test_app.py\n")
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", "tests/test_worker_camera.py", "tests/test_app.py"]))


if __name__ == "__main__":
    main()