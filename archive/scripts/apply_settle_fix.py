"""
apply_settle_fix.py  -  one-off helper (delete it afterwards).

What it does, in this order:
 1. Makes a backup: src/camera/camera_manager.py.backup  (refuses to overwrite an existing backup)
 2. Patches ONLY src/camera/camera_manager.py in memory. If any expected piece of code is not found it STOPS,
    writes NOTHING, and prints the relevant current section instead of guessing.
 3. Writes the patched file, checks that it compiles.
 4. Creates the new regression test file tests/test_camera_settle.py (only if it does not exist).
 5. Runs: python -m pytest -q

The fix: CameraManager.capture_once() used to return the FIRST frame after opening the camera. A virtual camera
(DroidCam) sends a "Start DroidCam" placeholder first. It now keeps reading for SETTLE_SECONDS (2.0) and returns
the LATEST frame, like the continuous preview does.

Run from the project root, .venv active:   python apply_settle_fix.py
"""

import difflib
import py_compile
import re
import subprocess
import sys
from pathlib import Path

TARGET = Path("src/camera/camera_manager.py")
BACKUP = Path("src/camera/camera_manager.py.backup")
TEST_FILE = Path("tests/test_camera_settle.py")

CONSTANTS = '''# A virtual camera (for example DroidCam) can send a placeholder picture ("Start DroidCam") for the first
# frames while its stream starts. A single capture therefore keeps reading for this long and returns the
# LATEST frame, exactly like the continuous preview shows the live picture.
SETTLE_SECONDS = 2.0
SETTLE_MAX_FAILED_READS = 20


'''

NEW_METHODS = '''    def _latest_frame_after_settle(self) -> Optional[np.ndarray]:
        """Keep reading for the settle time and return the latest frame (not the very first one)."""
        settle = SETTLE_SECONDS if self._settle_seconds is None else self._settle_seconds
        latest, failed_reads = self.first_frame, 0
        started = self._clock()
        while self._clock() - started < settle:
            frame = self.read_frame()
            if frame is None:
                failed_reads += 1
                if failed_reads >= SETTLE_MAX_FAILED_READS:
                    break
                self._sleep(0.05)
                continue
            latest, failed_reads = frame, 0
        return latest

    def capture_once(self) -> Optional[np.ndarray]:
        """
        Start the camera, let the stream settle, return the LATEST real frame, and release again.
        The very first frame is NOT used: virtual cameras can send a placeholder picture first.
        """
        try:
            if not self.start():
                return None
            return self._latest_frame_after_settle()
        finally:
            self.release()

'''

TEST_CODE = '''"""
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
                            sleep=NO_SLEEP, passes=1, settle_seconds=0.0)
    assert manager.capture_once() is None
    assert device.released
'''


class PatchError(Exception):
    pass


def current_sections(text):
    parts = []
    cls = text.find("class CameraManager")
    if cls != -1:
        parts.append("--- class CameraManager (start) ---\n" + "\n".join(text[cls:].splitlines()[:45]))
    m = re.search(r"^    def capture_once\(self\).*?(?=^    def |^    @|^\S|\Z)", text, re.S | re.M)
    parts.append("--- capture_once (current) ---\n" + (m.group(0) if m else "NOT FOUND"))
    return "\n\n".join(parts)


def patch(src):
    if "_latest_frame_after_settle" in src or "SETTLE_SECONDS" in src:
        raise PatchError("The settle fix seems to be applied already. Nothing to do.")
    if not re.search(r"^import time\b", src, re.M):
        raise PatchError("'import time' not found at the top of the file.")

    m = re.search(r"^from typing import (.+)$", src, re.M)
    if not m or "(" in m.group(1):
        raise PatchError("Single-line 'from typing import ...' not found.")
    names = [n.strip() for n in m.group(1).split(",")]
    if "Callable" not in names:
        src = src[:m.start()] + "from typing import " + ", ".join(names + ["Callable"]) + src[m.end():]

    anchor = re.search(r"^def parse_source\(", src, re.M)
    if not anchor:
        raise PatchError("'def parse_source(' not found (cannot place the constants).")
    src = src[:anchor.start()] + CONSTANTS + src[anchor.start():]

    cls = src.find("class CameraManager")
    init = src.find("def __init__", cls)
    end = src.find("    ) -> None:", init)
    if cls == -1 or init == -1 or end == -1:
        raise PatchError("CameraManager.__init__ signature not found in the expected form.")
    head = src[:end].rstrip("\n")
    if not head.endswith(","):
        head += ","
    head += "\n        settle_seconds: Optional[float] = None,\n        clock: Callable[[], float] = time.monotonic,\n"
    src = head + src[end:]

    assign = re.compile(r"^(\s+)self\.source\b[^\n]*parse_source\(source\)[^\n]*\n", re.M)
    m = assign.search(src, src.find("def __init__", cls))
    if not m:
        raise PatchError("'self.source ... = parse_source(source)' not found inside CameraManager.__init__.")
    indent = m.group(1)
    addition = (f"{indent}self._settle_seconds = settle_seconds  # None = use SETTLE_SECONDS\n"
                f"{indent}self._clock = clock\n")
    src = src[:m.end()] + addition + src[m.end():]

    m = re.search(r"^    def capture_once\(self\).*?(?=^    def |^    @|^\S|\Z)", src, re.S | re.M)
    if not m or "return self.first_frame" not in m.group(0):
        raise PatchError("capture_once() does not look like the version that returns self.first_frame.")
    src = src[:m.start()] + NEW_METHODS + src[m.end():]
    compile(src, str(TARGET), "exec")
    return src


def main():
    if not TARGET.is_file():
        sys.exit(f"STOP: {TARGET} not found. Run this from D:\\FairStrike_Final.")
    if BACKUP.exists():
        sys.exit(f"STOP: {BACKUP} already exists. I will not overwrite a backup. Rename or remove it first.")
    original = TARGET.read_text(encoding="utf-8")
    BACKUP.write_text(original, encoding="utf-8")
    print(f"Backup created: {BACKUP}")
    try:
        patched = patch(original)
    except (PatchError, SyntaxError) as error:
        print(f"\nSTOP: the fix was NOT applied (no file was changed, only the backup exists).\nReason: {error}\n")
        print(current_sections(original))
        sys.exit(1)

    TARGET.write_text(patched, encoding="utf-8")
    py_compile.compile(str(TARGET), doraise=True)
    print(f"Patched: {TARGET} (compiles OK)\n")
    print("".join(difflib.unified_diff(original.splitlines(True), patched.splitlines(True),
                                        "camera_manager.py.backup", "camera_manager.py")))
    if TEST_FILE.exists():
        print(f"{TEST_FILE} already exists, left untouched.")
    else:
        TEST_FILE.write_text(TEST_CODE, encoding="utf-8")
        print(f"Created new test file: {TEST_FILE}")
    print("\nRunning: python -m pytest -q\n")
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q"]))


if __name__ == "__main__":
    main()