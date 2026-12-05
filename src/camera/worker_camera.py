"""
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
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_OBSENSOR", "0")

import argparse  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable, Dict, List, Optional, Tuple, Union  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.camera_manager import FrameStatus

Source = Union[int, str]
WORKER_SCRIPT = Path(__file__).resolve()
RESTART_PAUSE_SECONDS = 1.5       # a released camera is not restarted sooner than this
HEARTBEAT_TIMEOUT_SECONDS = 20.0  # the child stops itself if the app stops touching the "alive" file
RING_BUFFER_SIZE = 48             # rolling chronological frame buffer (~1.6-2.0s at 25-30fps) for fast shots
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
        self.last_frame_status: FrameStatus = FrameStatus.CAMERA_FAULT
        self.last_frame_id: int = 0
        self.last_capture_timestamp: float = 0.0
        self.frames_dropped: int = 0
        self.queue_size: int = 0
        self.camera_fps: float = 0.0
        self._fps_timestamps: List[float] = []
        self._proc: Optional[subprocess.Popen] = None
        self._dir: Optional[Path] = None
        self._log = None
        self._last_mtime: Optional[int] = None
        self._last_beat = 0.0
        self._last_ring_seq: int = 0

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

    def _ring_files(self) -> List[Tuple[int, Path]]:
        if self._dir is None:
            return []
        entries: List[Tuple[int, Path]] = []
        try:
            for p in self._dir.iterdir():
                name = p.name
                if name.startswith("ring_") and name.endswith(".jpg"):
                    try:
                        seq = int(name[5:-4])
                        entries.append((seq, p))
                    except ValueError:
                        continue
        except OSError:
            return []
        entries.sort(key=lambda item: item[0])
        return entries

    def _validate_frame(self, frame: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if frame is None:
            return None
        if frame.size == 0:
            self.last_error = "Empty frame received from camera worker."
            self.last_frame_status = FrameStatus.EMPTY
            return None
        h, w = frame.shape[:2]
        if h < 50 or w < 50:
            self.last_error = f"Invalid frame size from camera worker: {w}x{h}."
            self.last_frame_status = FrameStatus.WRONG_SIZE
            return None
        return frame

    def _record_valid_frame(self) -> None:
        self.frames_read += 1
        self.last_frame_id = self.frames_read
        now = time.time()
        self.last_capture_timestamp = now
        self.last_frame_status = FrameStatus.OK
        self._fps_timestamps.append(now)
        if len(self._fps_timestamps) > 30:
            self._fps_timestamps = self._fps_timestamps[-30:]
        if len(self._fps_timestamps) >= 2:
            span = self._fps_timestamps[-1] - self._fps_timestamps[0]
            if span > 1e-4:
                self.camera_fps = round((len(self._fps_timestamps) - 1) / span, 1)

    def _load_path(self, path: Path) -> Optional[np.ndarray]:
        try:
            data = path.read_bytes()
        except OSError:
            return None
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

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
        ring = self._ring_files()
        self._last_ring_seq = max(0, ring[-1][0] - 1) if ring else 0
        return True

    def read_pending_frames(self, max_batch: int = 12) -> List[np.ndarray]:
        """Return up to `max_batch` unread chronological frames from the ring buffer.

        Drains oldest-unread first so short fast-shot bursts are never skipped.
        Falls back to single `read_frame()` if the active worker does not write ring files.
        """
        if self._proc is None or self._dir is None:
            self.last_error = "The camera is not running."
            self.last_frame_status = FrameStatus.CAMERA_FAULT
            return []

        deadline = self._clock() + 1.0
        while True:
            self._beat()
            ring = self._ring_files()
            if ring:
                new_entries = [(seq, p) for seq, p in ring if seq > self._last_ring_seq]
                if new_entries:
                    limit = max(1, max_batch)
                    # Measure unread queue depth & account for any sequence gap / buffer overflow
                    expected_start = self._last_ring_seq + 1
                    gap = max(0, new_entries[0][0] - expected_start)
                    if gap > 0 and self._last_ring_seq > 0:
                        self.frames_dropped += gap
                    self.queue_size = len(new_entries)
                    if len(new_entries) >= RING_BUFFER_SIZE - 4:
                        skipped = max(0, len(new_entries) - limit)
                        self.frames_dropped += skipped
                        batch = new_entries[-limit:]
                    else:
                        batch = new_entries[:limit]
                    frames: List[np.ndarray] = []
                    for seq, path in batch:
                        decoded = self._validate_frame(self._load_path(path))
                        self._last_ring_seq = seq
                        if decoded is not None:
                            self._record_valid_frame()
                            frames.append(decoded)
                    try:
                        self._last_mtime = (self._dir / "latest.jpg").stat().st_mtime_ns
                    except OSError:
                        pass
                    if frames:
                        return frames
            else:
                # Worker without ring files (e.g. unit-test fake workers) -> standard path
                single = self.read_frame()
                return [single] if single is not None else []

            if not self.is_running:
                self.last_error = self._failure_message("The camera worker stopped")
                self.last_frame_status = FrameStatus.CAMERA_FAULT
                return []
            if self._clock() > deadline:
                self.last_error = "No new frame received from the camera worker (the camera may be disconnected)."
                self.last_frame_status = FrameStatus.STALE
                return []
            self._sleep(0.01)

    def read_frame(self) -> Optional[np.ndarray]:
        """The newest frame that is newer than the previous one, or None (with last_error set)."""
        if self._proc is None or self._dir is None:
            self.last_error = "The camera is not running."
            self.last_frame_status = FrameStatus.CAMERA_FAULT
            return None
        deadline = self._clock() + 1.0
        while True:
            self._beat()
            try:
                changed = (self._dir / "latest.jpg").stat().st_mtime_ns != self._last_mtime
            except OSError:
                changed = False
            if changed:
                frame = self._validate_frame(self._load_latest())
                if frame is not None:
                    self._record_valid_frame()
                    ring = self._ring_files()
                    if ring:
                        self._last_ring_seq = max(self._last_ring_seq, ring[-1][0])
                    return frame
            if not self.is_running:
                self.last_error = self._failure_message("The camera worker stopped")
                self.last_frame_status = FrameStatus.CAMERA_FAULT
                return None
            if self._clock() > deadline:
                self.last_error = "No new frame received from the camera worker (the camera may be disconnected)."
                self.last_frame_status = FrameStatus.STALE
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
            directory, self._dir = self._dir, None
            # On Windows, the worker's current-directory handle can be released a
            # moment after Popen.wait() returns. Retry transient sharing violations
            # instead of silently leaving a fairstrike_cam_* directory behind.
            for attempt in range(5):
                try:
                    shutil.rmtree(directory)
                    break
                except FileNotFoundError:
                    break
                except PermissionError as error:
                    if attempt == 4:
                        detail = (f"Temporary camera folder cleanup failed: {error}. "
                                  f"Folder: {directory}")
                        self.last_error = f"{self.last_error} {detail}".strip()
                        break
                    self._sleep(0.05 * (attempt + 1))
                except OSError as error:
                    detail = f"Temporary camera folder cleanup failed: {error}. Folder: {directory}"
                    self.last_error = f"{self.last_error} {detail}".strip()
                    break

    def __enter__(self) -> "WorkerCamera":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


# ---------------------------------------------------------------------------------------------- child process
def _atomic_write_jpg(tmp_path: Path, dest_path: Path, payload: bytes) -> None:
    tmp_path.write_bytes(payload)
    for _ in range(20):
        try:
            os.replace(tmp_path, dest_path)
            return
        except PermissionError:  # Windows: the reader has the file open for a moment
            time.sleep(0.002)


def _publish(out: Path, frame: np.ndarray, seq: int = 0) -> None:
    """Write newest frame atomically to both latest.jpg and chronological ring buffer."""
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return
    payload = buffer.tobytes()
    _atomic_write_jpg(out / "latest.tmp", out / "latest.jpg", payload)
    if seq > 0:
        _atomic_write_jpg(out / "ring.tmp", out / f"ring_{seq:06d}.jpg", payload)
        stale_seq = seq - RING_BUFFER_SIZE
        if stale_seq > 0:
            try:
                (out / f"ring_{stale_seq:06d}.jpg").unlink(missing_ok=True)
            except OSError:
                pass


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
    seq = 0
    try:
        while not (out / "stop").exists():
            if _heartbeat_expired(out):
                print("WORKER: the app stopped responding, exiting", flush=True)
                break
            ok, frame = capture.read()
            if ok and frame is not None and frame.size:
                failures = 0
                seq += 1
                _publish(out, frame, seq)
            else:
                failures += 1
                if args.loop and isinstance(source, str):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # video file used for tests: start again
                elif failures >= 300:
                    print("WORKER: the camera stopped delivering frames, exiting", flush=True)
                    break
                time.sleep(0.02)
            time.sleep(0.002)
    finally:
        capture.release()
    return 0


if __name__ == "__main__":
    sys.exit(_worker_main())
