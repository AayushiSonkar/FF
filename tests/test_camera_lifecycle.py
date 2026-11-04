"""
UNIT TEST (synthetic, fake cameras): camera lifecycle - release cool-down and start retry.
These tests do not prove that a real DroidCam works.
"""

import numpy as np
import pytest

from src.camera import phone_camera
from src.camera.camera_manager import CameraManager
from src.camera.phone_camera import BACKEND_DEFAULT, PhoneCamera


@pytest.fixture(autouse=True)
def clean_release_registry():
    phone_camera._last_release_at.clear()
    yield
    phone_camera._last_release_at.clear()


class Device:
    def __init__(self, delivers_frames=True):
        self.delivers_frames, self.released = delivers_frames, False

    def isOpened(self):
        return not self.released

    def read(self):
        if self.delivers_frames:
            return True, np.zeros((480, 640, 3), np.uint8)
        return False, None

    def set(self, *args):
        return True

    def release(self):
        self.released = True


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_cooldown_waits_when_the_same_camera_is_reopened_immediately():
    clock, waits = Clock(), []
    factory = lambda source, api: Device()
    first = PhoneCamera(1, capture_factory=factory, cooldown_seconds=1.5, clock=clock, sleep=waits.append)
    assert first.open()
    first.release()
    second = PhoneCamera(1, capture_factory=factory, cooldown_seconds=1.5, clock=clock, sleep=waits.append)
    assert second.open()
    assert waits == [pytest.approx(1.5)]
    second.release()


def test_cooldown_does_not_wait_when_enough_time_has_passed_or_for_another_camera():
    clock, waits = Clock(), []
    factory = lambda source, api: Device()
    camera = PhoneCamera(1, capture_factory=factory, cooldown_seconds=1.5, clock=clock, sleep=waits.append)
    camera.open()
    camera.release()
    clock.now += 2.0
    assert camera.open() and waits == []
    camera.release()
    other = PhoneCamera(0, capture_factory=factory, cooldown_seconds=1.5, clock=clock, sleep=waits.append)
    assert other.open() and waits == []
    other.release()


def test_fake_cameras_are_never_delayed_by_default():
    waits = []
    factory = lambda source, api: Device()
    for _ in range(3):
        camera = PhoneCamera(1, capture_factory=factory, sleep=waits.append)
        assert camera.open()
        camera.release()
    assert waits == []  # the cool-down only applies to real cv2 captures


def test_real_capture_factory_is_recognised_as_real_hardware():
    assert PhoneCamera(1)._cooldown_active() is True
    assert PhoneCamera(1, capture_factory=lambda s, a: Device())._cooldown_active() is False


def test_start_tries_again_when_the_first_attempt_gets_no_frame():
    created, pauses = [], []

    def factory(source, api):
        device = Device(delivers_frames=len(created) >= 1)  # the first open gives no frames, the next one does
        created.append(device)
        return device

    manager = CameraManager(1, backend=BACKEND_DEFAULT, capture_factory=factory, attempts=2, sleep=pauses.append)
    assert manager.start() is True
    assert pauses  # it really paused before the second try
    manager.release()
    assert all(d.released for d in created)


def test_start_fails_honestly_after_the_retry_and_releases_everything():
    created = []

    def factory(source, api):
        device = Device(delivers_frames=False)
        created.append(device)
        return device

    manager = CameraManager(1, backend=BACKEND_DEFAULT, capture_factory=factory, attempts=2, sleep=lambda s: None)
    assert manager.start() is False
    assert "no frame" in manager.last_error.lower()
    assert len(created) >= 2 and all(d.released for d in created)
