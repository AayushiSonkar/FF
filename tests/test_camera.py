"""
UNIT TEST (synthetic): camera logic with FAKE devices. No real camera is used.
These tests prove the logic only. They do NOT prove that DroidCam or any real camera works.
"""

import cv2
import numpy as np

from src import config
from src.camera.camera_manager import (
    SOURCE_KIND_INDEX,
    SOURCE_KIND_URL,
    CameraManager,
    format_scan_report,
    parse_source,
    scan_cameras,
    source_kind,
)
from src.camera.phone_camera import (
    BACKEND_DEFAULT,
    BACKEND_DSHOW,
    BACKEND_FFMPEG,
    BACKEND_MSMF,
    PhoneCamera,
    candidate_backends,
    probe_source,
)

NO_SLEEP = lambda seconds: None  # tests never wait


class FakeCapture:
    """mode: 'ok' = frames arrive, 'no_frame' = opens but never delivers, 'closed' = cannot open."""

    def __init__(self, mode="ok", raise_on_read=False):
        self.mode = mode
        self.raise_on_read = raise_on_read
        self.released = False

    def isOpened(self):
        return self.mode != "closed" and not self.released

    def read(self):
        if self.raise_on_read:
            raise cv2.error("simulated driver failure")
        if self.mode == "ok":
            return True, np.zeros((480, 640, 3), np.uint8)
        return False, None

    def set(self, prop, value):
        return True

    def release(self):
        self.released = True


class FakeFactory:
    """Behaviour per (source, api). Remembers every capture it created."""

    def __init__(self, behaviour, default="closed", raise_on_read=False):
        self.behaviour = behaviour
        self.default = default
        self.raise_on_read = raise_on_read
        self.created = []

    def __call__(self, source, api):
        capture = FakeCapture(self.behaviour.get((source, api), self.default), self.raise_on_read)
        self.created.append(capture)
        return capture

    def all_released(self):
        return all(c.released for c in self.created)


# DroidCam-like situation reported on the real laptop:
# index 1 via MSMF opens but gives no frame, DirectShow cannot open it, default works (hypothetical).
DROIDCAM_LIKE = {
    (0, cv2.CAP_MSMF): "ok",
    (1, cv2.CAP_MSMF): "no_frame",
    (1, cv2.CAP_DSHOW): "closed",
    (1, None): "ok",
}
WINDOWS = dict(is_windows=True)


# ---------------- parsing and backend selection ----------------
def test_parse_source():
    assert parse_source("1") == 1
    assert parse_source(2) == 2
    assert parse_source(" http://127.0.0.1:4747/video ") == "http://127.0.0.1:4747/video"
    assert parse_source("") == config.CAMERA_INDEX
    assert parse_source(None) == config.CAMERA_INDEX


def test_source_kind():
    assert source_kind(1) == SOURCE_KIND_INDEX
    assert source_kind("http://x/video") == SOURCE_KIND_URL


def test_backend_candidates_are_not_forced_to_directshow():
    windows = candidate_backends(1, is_windows=True)
    assert windows == [BACKEND_MSMF, BACKEND_DSHOW, BACKEND_DEFAULT]
    assert candidate_backends(1, is_windows=False) == [BACKEND_DEFAULT]
    assert candidate_backends("http://x/video") == [BACKEND_FFMPEG, BACKEND_DEFAULT]


# ---------------- low-level camera ----------------
def test_creating_camera_never_opens_it():
    factory = FakeFactory({})
    PhoneCamera(0, capture_factory=factory)
    assert factory.created == []


def test_camera_open_read_release_and_double_release():
    factory = FakeFactory({(0, None): "ok"})
    camera = PhoneCamera(0, capture_factory=factory)
    assert camera.open()
    ok, frame = camera.read()
    assert ok and frame.shape == (480, 640, 3)
    camera.release()
    camera.release()
    assert camera.read() == (False, None) and factory.all_released()


def test_factory_exception_is_handled():
    def boom(source, api):
        raise RuntimeError("driver error")

    assert not PhoneCamera(0, capture_factory=boom).open()


def test_probe_distinguishes_opened_from_frame_received():
    factory = FakeFactory({(1, cv2.CAP_MSMF): "no_frame"})
    result = probe_source(1, BACKEND_MSMF, factory, attempts=3, sleep=NO_SLEEP)
    assert result.opened and not result.frame_received
    assert "no frame" in result.message.lower()
    assert factory.all_released()


def test_probe_releases_even_when_read_raises():
    factory = FakeFactory({(1, None): "ok"}, raise_on_read=True)
    result = probe_source(1, BACKEND_DEFAULT, factory, attempts=2, sleep=NO_SLEEP)
    assert result.opened and not result.frame_received
    assert factory.all_released()


# ---------------- scanner ----------------
def test_scanner_reports_frame_status_honestly():
    factory = FakeFactory(DROIDCAM_LIKE)
    entries = scan_cameras(indices=(0, 1, 2), capture_factory=factory, attempts=2, sleep=NO_SLEEP, **WINDOWS)
    zero, one, two = entries
    assert zero.frame_ok and zero.best_probe.backend_name == BACKEND_MSMF.name
    assert one.frame_ok and one.best_probe.backend_name == BACKEND_DEFAULT.name  # found after MSMF failed
    assert [p.opened for p in one.probes] == [True, False, True]
    assert not two.opened and not two.frame_ok and two.status == "Not available"


def test_device_that_opens_without_frames_is_not_called_available():
    factory = FakeFactory({(1, cv2.CAP_MSMF): "no_frame", (1, cv2.CAP_DSHOW): "closed", (1, None): "no_frame"})
    entry = scan_cameras(indices=(1,), capture_factory=factory, attempts=2, sleep=NO_SLEEP, **WINDOWS)[0]
    assert entry.opened and not entry.frame_ok
    assert "NO frame received" in entry.status
    assert "available" not in entry.status.lower().replace("not available", "")


def test_scanner_releases_every_camera_it_opened():
    factory = FakeFactory(DROIDCAM_LIKE)
    scan_cameras(indices=(0, 1, 2, 3, 4), capture_factory=factory, attempts=2, sleep=NO_SLEEP, **WINDOWS)
    assert factory.created and factory.all_released()


def test_scan_report_text_contains_rows():
    factory = FakeFactory(DROIDCAM_LIKE)
    report = format_scan_report(scan_cameras((0, 1), factory, 2, 0, NO_SLEEP, True))
    assert "Media Foundation" in report and "DirectShow" in report


# ---------------- manager ----------------
def test_manager_creation_does_not_open_camera():
    factory = FakeFactory({})
    CameraManager(1, capture_factory=factory)
    assert factory.created == []


def test_manager_uses_the_selected_index_not_zero():
    seen = []

    def factory(source, api):
        seen.append(source)
        return FakeCapture("ok")

    manager = CameraManager(3, backend=BACKEND_DEFAULT, capture_factory=factory, sleep=NO_SLEEP)
    assert manager.start()
    assert set(seen) == {3}
    manager.release()


def test_manager_falls_back_to_a_backend_that_really_delivers_frames(monkeypatch):
    import src.camera.camera_manager as module

    original = module.candidate_backends
    # Force the Windows candidate order so the test behaves the same on every operating system.
    monkeypatch.setattr(module, "candidate_backends", lambda source, is_windows=None: original(source, True))
    factory = FakeFactory(DROIDCAM_LIKE)
    manager = CameraManager(1, capture_factory=factory, attempts=2, sleep=NO_SLEEP)
    assert manager.start()
    assert manager.backend_name == BACKEND_DEFAULT.name
    assert manager.first_frame is not None and manager.is_running
    manager.release()
    assert factory.all_released()


def test_manager_start_fails_honestly_when_no_frames_arrive():
    factory = FakeFactory({(1, None): "no_frame"})
    manager = CameraManager(1, backend=BACKEND_DEFAULT, capture_factory=factory, attempts=2, sleep=NO_SLEEP)
    assert manager.start() is False
    assert not manager.is_running and manager.first_frame is None
    assert "opened but no frame received" in manager.last_error
    assert "Windows Camera app" in manager.last_error
    assert factory.all_released()
    assert manager.read_frame() is None


def test_manager_reads_frames_and_releases():
    factory = FakeFactory({(0, None): "ok"})
    manager = CameraManager(0, backend=BACKEND_DEFAULT, capture_factory=factory, sleep=NO_SLEEP)
    assert manager.start() and manager.is_running
    assert manager.read_frame() is not None
    assert manager.frames_read == 1
    manager.release()
    assert not manager.is_running and factory.all_released()


def test_capture_once_always_releases():
    factory = FakeFactory({(0, None): "ok"})
    manager = CameraManager(0, backend=BACKEND_DEFAULT, capture_factory=factory, sleep=NO_SLEEP)
    frame = manager.capture_once()
    assert frame is not None and frame.shape == (480, 640, 3)
    assert factory.all_released() and not manager.is_running

    broken = FakeFactory({(0, None): "no_frame"})
    assert CameraManager(0, backend=BACKEND_DEFAULT, capture_factory=broken, attempts=1, sleep=NO_SLEEP).capture_once() is None
    assert broken.all_released()


def test_manager_context_manager_releases():
    factory = FakeFactory({(0, None): "ok"})
    with CameraManager(0, backend=BACKEND_DEFAULT, capture_factory=factory, sleep=NO_SLEEP) as manager:
        assert manager.is_running
    assert factory.all_released()
