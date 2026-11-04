"""
UNIT TEST (synthetic): capture_once() must return the LIVE picture, not the first (placeholder) frame.
Fake devices only. These tests do not prove that a real DroidCam works.
"""

import numpy as np

from src.camera.camera_manager import CameraManager
from src.camera.phone_camera import BACKEND_DEFAULT

NO_SLEEP = lambda seconds: None


class PlaceholderThenLive:
    """Like DroidCam: the first reads return a placeholder picture (value 10), later reads the live one (200)."""

    def __init__(self, placeholder_reads=8):
        self.reads, self.placeholder_reads, self.released = 0, placeholder_reads, False

    def isOpened(self):
        return not self.released

    def read(self):
        self.reads += 1
        value = 10 if self.reads <= self.placeholder_reads else 200
        return True, np.full((480, 640, 3), value, np.uint8)

    def set(self, *args):
        return True

    def release(self):
        self.released = True


class FakeClock:
    def __init__(self, step=0.1):
        self.now, self.step = 0.0, step

    def __call__(self):
        self.now += self.step
        return self.now


def make_manager(device, settle, step=0.1):
    return CameraManager(1, backend=BACKEND_DEFAULT, capture_factory=lambda source, api: device,
                         sleep=NO_SLEEP, settle_seconds=settle, clock=FakeClock(step))


def test_capture_once_returns_the_live_frame_not_the_placeholder():
    device = PlaceholderThenLive(placeholder_reads=8)
    manager = make_manager(device, settle=2.0)
    frame = manager.capture_once()
    assert frame is not None and int(frame.mean()) == 200   # live picture
    assert int(manager.first_frame.mean()) == 10            # the first frame WAS the placeholder (the old bug)
    assert device.released


def test_capture_once_without_settle_would_return_the_placeholder():
    manager = make_manager(PlaceholderThenLive(placeholder_reads=8), settle=0.0)
    assert int(manager.capture_once().mean()) == 10         # documents why the settle time is needed


def test_capture_once_keeps_the_last_good_frame_if_reads_fail_later():
    class Dies(PlaceholderThenLive):
        def read(self):
            self.reads += 1
            if self.reads > 6:
                return False, None
            return True, np.full((480, 640, 3), 77, np.uint8)

    device = Dies()
    frame = make_manager(device, settle=60.0, step=0.001).capture_once()
    assert frame is not None and int(frame.mean()) == 77
    assert device.released


def test_capture_once_releases_the_camera_when_no_frame_ever_arrives():
    class Silent:
        released = False

        def isOpened(self):
            return not self.released

        def read(self):
            return False, None

        def set(self, *args):
            return True

        def release(self):
            self.released = True

    device = Silent()
    manager = CameraManager(1, backend=BACKEND_DEFAULT, capture_factory=lambda s, a: device, attempts=2,
                            sleep=NO_SLEEP, settle_seconds=0.0)
    assert manager.capture_once() is None
    assert device.released
