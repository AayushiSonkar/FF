"""
apply_camera_lifecycle_fix.py  -  one-off helper (delete it afterwards).

Makes three SMALL changes. It patches in memory first and writes NOTHING if any required piece is not found
(it then prints what it could not find). Backups are made as *.backup2 (an existing backup is never overwritten).

 1. src/camera/phone_camera.py   Real cameras are not reopened sooner than 1.5 s after their last release
                                 (Media Foundation / DroidCam can come back without frames right after a release).
                                 Fake cameras used in tests are NOT delayed.
 2. src/camera/camera_manager.py CameraManager.start() tries again once after a short pause when no frame arrived
                                 (skipped automatically if your start() already retries). The settle logic of
                                 capture_once() is not touched.
 3. src/app/streamlit_app.py     "Detect Cameras" no longer overwrites the camera the user already selected
                                 (optional change: skipped with a note if the line is not found).
 + creates tests/test_camera_lifecycle.py (only if it does not exist) and runs: python -m pytest -q

Run from the project root, .venv active:   python apply_camera_lifecycle_fix.py
"""

import difflib
import py_compile
import re
import subprocess
import sys
from pathlib import Path

PHONE = Path("src/camera/phone_camera.py")
MANAGER = Path("src/camera/camera_manager.py")
APP = Path("src/app/streamlit_app.py")
TEST_FILE = Path("tests/test_camera_lifecycle.py")


class PatchError(Exception):
    pass


# ----------------------------------------------------------------------------------------------- phone_camera.py
REGISTRY = '''# Media Foundation and virtual cameras (for example DroidCam) can come back WITHOUT frames if the same device is
# reopened immediately after it was released. Real cameras are therefore not reopened sooner than this after their
# last release. The wait applies only to real cv2 captures, never to the fake cameras used in tests.
RELEASE_COOLDOWN_SECONDS = 1.5
_last_release_at: Dict[Source, float] = {}  # monotonic time of the last release, per camera source


'''

REAL_FACTORY_LINE = "_REAL_CAPTURE_FACTORY = default_capture_factory\n\n\n"

NEW_RELEASE = '''    def _cooldown_active(self) -> bool:
        return self._cooldown is not None or self._factory is _REAL_CAPTURE_FACTORY

    def _wait_for_cooldown(self) -> None:
        """Wait (only if needed) until the camera has rested long enough since its last release."""
        if not self._cooldown_active():
            return
        seconds = RELEASE_COOLDOWN_SECONDS if self._cooldown is None else self._cooldown
        last = _last_release_at.get(self.source)
        if last is None or seconds <= 0:
            return
        remaining = seconds - (self._clock() - last)
        if remaining > 0:
            self._sleep(remaining)

    def release(self) -> None:
        """Release the camera. Calling it twice is safe."""
        capture, self._capture = self._capture, None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass
            if self._cooldown_active():
                _last_release_at[self.source] = self._clock()


'''


def patch_phone(src):
    if "RELEASE_COOLDOWN_SECONDS" in src:
        raise PatchError("phone_camera.py already contains the cooldown.")
    m = re.search(r"^from typing import (.+)$", src, re.M)
    if not m or "(" in m.group(1):
        raise PatchError("Single-line 'from typing import ...' not found in phone_camera.py.")
    names = [n.strip() for n in m.group(1).split(",")]
    if "Dict" not in names:
        src = src[:m.start()] + "from typing import " + ", ".join(names + ["Dict"]) + src[m.end():]

    m = re.search(r"^@dataclass\(frozen=True\)\nclass Backend", src, re.M)
    if not m:
        raise PatchError("'class Backend' not found in phone_camera.py.")
    src = src[:m.start()] + REGISTRY + src[m.start():]

    m = re.search(r"^class PhoneCamera:", src, re.M)
    if not m or "def default_capture_factory" not in src:
        raise PatchError("'class PhoneCamera' or 'default_capture_factory' not found in phone_camera.py.")
    src = src[:m.start()] + REAL_FACTORY_LINE + src[m.start():]

    init = re.search(r"(        height: Optional\[int\] = None,\n)(    \) -> None:)", src)
    if not init:
        raise PatchError("PhoneCamera.__init__ signature not in the expected form.")
    src = (src[:init.end(1)]
           + "        cooldown_seconds: Optional[float] = None,\n"
             "        clock: Callable[[], float] = time.monotonic,\n"
             "        sleep: Callable[[float], None] = time.sleep,\n"
           + src[init.end(1):])
    body = re.search(r"        self\._height = height\n        self\._capture = None\n", src)
    if not body:
        raise PatchError("PhoneCamera.__init__ body not in the expected form.")
    src = (src[:body.end()]
           + "        self._cooldown = cooldown_seconds  # None = RELEASE_COOLDOWN_SECONDS for real cameras only\n"
             "        self._clock = clock\n"
             "        self._sleep = sleep\n"
           + src[body.end():])

    opn = re.search(r"        self\.release\(\)\n        try:\n            capture = self\._factory\(self\.source, self\.backend\.api\)", src)
    if not opn:
        raise PatchError("PhoneCamera.open() does not look like the expected version.")
    src = src[:opn.start()] + "        self.release()\n        self._wait_for_cooldown()\n        try:\n            capture = self._factory(self.source, self.backend.api)" + src[opn.end():]

    rel = re.search(r"^    def release\(self\) -> None:.*?(?=^def |\Z)", src, re.S | re.M)
    if not rel or "capture.release()" not in rel.group(0):
        raise PatchError("PhoneCamera.release() does not look like the expected version.")
    src = src[:rel.start()] + NEW_RELEASE + src[rel.end():]
    compile(src, str(PHONE), "exec")
    return src


# --------------------------------------------------------------------------------------------- camera_manager.py
START_CONSTANTS = '''# If no frame arrives on the first start, try once more after a short pause (a camera can need a second try).
START_ATTEMPTS = 2
START_RETRY_PAUSE = 1.0


'''

START_WRAPPER = '''    def start(self) -> bool:
        """Start the camera; if the device opened but gave no frame, try once more after a short pause."""
        for attempt in range(START_ATTEMPTS):
            if self._start_once():
                return True
            device_opened_without_frame = "opened but no frame" in self.last_error
            if attempt == START_ATTEMPTS - 1 or not device_opened_without_frame:
                break  # nothing could even be opened: a second try would only waste time
            getattr(self, "_sleep", time.sleep)(START_RETRY_PAUSE)
        return False

    def _start_once(self) -> bool:
'''


def patch_manager(src):
    m = re.search(r"^    def start\(self\) -> bool:.*?(?=^    def |\Z)", src, re.S | re.M)
    if not m:
        raise PatchError("CameraManager.start() not found.")
    if "self._passes" in m.group(0):
        return None  # already retries internally: nothing to change
    if "START_ATTEMPTS" in src:
        raise PatchError("camera_manager.py already contains START_ATTEMPTS.")
    if not re.search(r"^import time\b", src, re.M):
        raise PatchError("'import time' not found in camera_manager.py.")
    anchor = re.search(r"^def parse_source\(", src, re.M)
    if not anchor:
        raise PatchError("'def parse_source(' not found in camera_manager.py.")
    src = src[:anchor.start()] + START_CONSTANTS + src[anchor.start():]
    src = src.replace("    def start(self) -> bool:\n", START_WRAPPER, 1)
    compile(src, str(MANAGER), "exec")
    return src


# --------------------------------------------------------------------------------------------- streamlit_app.py
def patch_app(src):
    pattern = re.compile(r"^(\s+)st\.session_state\.camera_select_index = working\[0\] if working else entries\[0\]\.index\n", re.M)
    m = pattern.search(src)
    if not m:
        return None
    indent = m.group(1)
    replacement = (
        f"{indent}if st.session_state.get(\"camera_select_index\") not in [e.index for e in entries]:\n"
        f"{indent}    # keep the camera the user already selected; only choose one when there is no valid choice yet\n"
        f"{indent}    st.session_state.camera_select_index = working[0] if working else entries[0].index\n"
    )
    src = src[:m.start()] + replacement + src[m.end():]
    compile(src, str(APP), "exec")
    return src


TEST_CODE = '''"""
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
'''


def sections(path, text):
    out = [f"--- {path} (first 25 lines) ---", "\n".join(text.splitlines()[:25])]
    return "\n".join(out)


def main():
    files = {PHONE: None, MANAGER: None, APP: None}
    for path in files:
        if not path.is_file():
            sys.exit(f"STOP: {path} not found. Run this from D:\\FairStrike_Final.")
        files[path] = path.read_text(encoding="utf-8")
        backup = path.with_name(path.name + ".backup2")
        if backup.exists():
            sys.exit(f"STOP: {backup} already exists. I will not overwrite a backup. Rename or remove it first.")

    patched, notes = {}, []
    try:
        patched[PHONE] = patch_phone(files[PHONE])
        result = patch_manager(files[MANAGER])
        if result is None:
            notes.append("camera_manager.py: start() already retries internally, left unchanged.")
        else:
            patched[MANAGER] = result
        result = patch_app(files[APP])
        if result is None:
            notes.append("streamlit_app.py: the 'camera_select_index = working[0] ...' line was not found, left unchanged.")
        else:
            patched[APP] = result
    except (PatchError, SyntaxError) as error:
        print(f"STOP: nothing was changed (no file written, no backup made).\nReason: {error}\n")
        for path, text in files.items():
            print(sections(path, text), "\n")
        sys.exit(1)

    for path, text in patched.items():
        backup = path.with_name(path.name + ".backup2")
        backup.write_text(files[path], encoding="utf-8")
        path.write_text(text, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        print(f"Patched {path} (backup: {backup.name})")
        print("".join(difflib.unified_diff(files[path].splitlines(True), text.splitlines(True),
                                            backup.name, path.name)))
    for note in notes:
        print("NOTE:", note)
    if TEST_FILE.exists():
        print(f"{TEST_FILE} already exists, left untouched.")
    else:
        TEST_FILE.write_text(TEST_CODE, encoding="utf-8")
        print(f"Created new test file: {TEST_FILE}")
    print("\nRunning: python -m pytest -q\n")
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q"]))


if __name__ == "__main__":
    main()