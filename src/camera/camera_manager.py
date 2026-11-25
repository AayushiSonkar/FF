"""
FairStrike - camera_manager.py
High-level camera control: detect cameras, start (with backend fallback), read frames, release.

Rules this module follows:
- Importing it or creating a CameraManager never opens a camera.
- A camera counts as "working" only after a real frame has been received.
- The caller chooses the source (index or URL); no index is assumed to be the right one.
- Device names are NOT invented: OpenCV does not reliably report them.

Diagnostic tool (run from the project root):  python -m src.camera.camera_manager
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence, Union, Callable

import numpy as np

from src import config
from src.camera.phone_camera import (
    Backend,
    CaptureFactory,
    PhoneCamera,
    ProbeResult,
    SleepFunction,
    Source,
    candidate_backends,
    probe_source,
)


class FrameStatus(str, Enum):
    OK = "OK"
    READ_FAILED = "READ_FAILED"
    EMPTY = "EMPTY"
    WRONG_SIZE = "WRONG_SIZE"
    STALE = "STALE"
    CAMERA_FAULT = "CAMERA_FAULT"

DEFAULT_SCAN_INDICES = (0, 1, 2, 3, 4)
SOURCE_KIND_INDEX = "Windows camera (index)"
SOURCE_KIND_URL = "Network camera URL"

TROUBLESHOOTING_HINT = (
    "Close other apps that may be using the camera (for example the Windows Camera app or a browser tab), "
    "make sure the phone camera app is connected and started, then try again. "
    "For a detailed report run: python -m src.camera.camera_manager"
)


# A virtual camera (for example DroidCam) can send a placeholder picture ("Start DroidCam") for the first
# frames while its stream starts. A single capture therefore keeps reading for this long and returns the
# LATEST frame, exactly like the continuous preview shows the live picture.
SETTLE_SECONDS = 2.0
SETTLE_MAX_FAILED_READS = 20


# If no frame arrives on the first start, try once more after a short pause (a camera can need a second try).
START_ATTEMPTS = 2
START_RETRY_PAUSE = 1.0


def parse_source(text: Union[str, int, None]) -> Source:
    """'1' -> index 1; 'http://...' -> URL string; empty/None -> config.CAMERA_INDEX (default only)."""
    if text is None:
        return config.CAMERA_INDEX
    if isinstance(text, int):
        return text
    cleaned = text.strip()
    if cleaned == "":
        return config.CAMERA_INDEX
    if cleaned.isdigit():
        return int(cleaned)
    return cleaned


def source_kind(source: Source) -> str:
    return SOURCE_KIND_URL if isinstance(source, str) else SOURCE_KIND_INDEX


@dataclass
class CameraScanEntry:
    """Scan result for one camera index (all backends that were tried)."""

    index: int
    probes: List[ProbeResult] = field(default_factory=list)

    @property
    def opened(self) -> bool:
        return any(p.opened for p in self.probes)

    @property
    def frame_ok(self) -> bool:
        return any(p.frame_received for p in self.probes)

    @property
    def best_probe(self) -> Optional[ProbeResult]:
        return next((p for p in self.probes if p.frame_received), None)

    @property
    def status(self) -> str:
        """Honest status text. 'Available' is never used unless a frame was received."""
        best = self.best_probe
        if best is not None:
            return f"Frame received ({best.backend_name}, {best.width}x{best.height})"
        if self.opened:
            tried = ", ".join(p.backend_name for p in self.probes if p.opened)
            return f"Device opens ({tried}) but NO frame received"
        return "Not available"


def scan_cameras(
    indices: Sequence[int] = DEFAULT_SCAN_INDICES,
    capture_factory: Optional[CaptureFactory] = None,
    attempts: int = 15,
    delay: float = 0.2,
    sleep: SleepFunction = time.sleep,
    is_windows: Optional[bool] = None,
) -> List[CameraScanEntry]:
    """
    Test camera indices one by one. Each probe opens the camera, tries to read a frame and
    releases it immediately, so no camera handle stays open.
    For every index the backends are tried in order until one delivers a frame.
    """
    entries: List[CameraScanEntry] = []
    for index in indices:
        entry = CameraScanEntry(index)
        for backend in candidate_backends(index, is_windows):
            result = probe_source(index, backend, capture_factory, attempts, delay, sleep)
            entry.probes.append(result)
            if result.frame_received:
                break
        entries.append(entry)
    return entries


class CameraManager:
    """Owns one camera for its lifetime: start -> read_frame -> release."""

    def __init__(
        self,
        source: Union[str, int, None] = None,
        backend: Optional[Backend] = None,
        capture_factory: Optional[CaptureFactory] = None,
        attempts: int = 5,
        delay: float = 0.1,
        sleep: SleepFunction = time.sleep,
        settle_seconds: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.source: Source = parse_source(source)
        self._settle_seconds = settle_seconds  # None = use SETTLE_SECONDS
        self._clock = clock
        self.requested_backend = backend
        self._factory = capture_factory
        self._attempts = attempts
        self._delay = delay
        self._sleep = sleep
        self._camera: Optional[PhoneCamera] = None
        self.backend_name: str = ""
        self.first_frame: Optional[np.ndarray] = None
        self.last_error: str = ""
        self.frames_read: int = 0
        self.last_frame_status: FrameStatus = FrameStatus.CAMERA_FAULT
        self.last_frame_id: int = 0
        self.last_capture_timestamp: float = 0.0

    @property
    def is_running(self) -> bool:
        return self._camera is not None and self._camera.is_opened()

    def start(self) -> bool:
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
        """
        Start the camera. Returns True ONLY if a real frame was received.
        If no backend is requested, all candidate backends are tried in order.
        """
        self.release()
        backends = [self.requested_backend] if self.requested_backend else candidate_backends(self.source)
        failures: List[str] = []
        for backend in backends:
            camera = PhoneCamera(self.source, backend, self._factory)
            if not camera.open():
                failures.append(f"{backend.name}: could not open")
                continue
            frame = camera.read_first_frame(self._attempts, self._delay, self._sleep)
            if frame is None:
                camera.release()
                failures.append(f"{backend.name}: opened but no frame received")
                continue
            self._camera, self.backend_name, self.first_frame = camera, backend.name, frame
            self.last_error = ""
            return True
        self.last_error = (
            f"No frame could be received from source '{self.source}'. Tried: "
            + "; ".join(failures) + ". " + TROUBLESHOOTING_HINT
        )
        return False

    def read_frame(self) -> Optional[np.ndarray]:
        """Return one BGR frame, or None (with last_error set)."""
        if self._camera is None:
            self.last_error = "The camera is not running."
            self.last_frame_status = FrameStatus.CAMERA_FAULT
            return None
        ok, frame = self._camera.read()
        if not ok or frame is None:
            self.last_error = "No frame received from the camera (it may have been disconnected)."
            self.last_frame_status = FrameStatus.READ_FAILED
            return None
        if frame.size == 0:
            self.last_error = "Empty frame received from camera."
            self.last_frame_status = FrameStatus.EMPTY
            return None
        h, w = frame.shape[:2]
        if h < 50 or w < 50:
            self.last_error = f"Invalid frame size: {w}x{h}."
            self.last_frame_status = FrameStatus.WRONG_SIZE
            return None
        self.frames_read += 1
        self.last_frame_id = self.frames_read
        self.last_capture_timestamp = time.time()
        self.last_frame_status = FrameStatus.OK
        return frame

    def read_pending_frames(self, max_batch: int = 1) -> List[np.ndarray]:
        """Return available new frames as a list (single latest frame for direct OpenCV capture)."""
        frame = self.read_frame()
        return [frame] if frame is not None else []

    def _latest_frame_after_settle(self) -> Optional[np.ndarray]:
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

    def release(self) -> None:
        camera, self._camera = self._camera, None
        if camera is not None:
            camera.release()

    def __enter__(self) -> "CameraManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def format_scan_report(entries: Sequence[CameraScanEntry]) -> str:
    lines = ["Index | Backend                  | Opened | Frame | Size", "-" * 62]
    for entry in entries:
        for probe in entry.probes:
            size = f"{probe.width}x{probe.height}" if probe.frame_received else "-"
            lines.append(f"{entry.index:<5} | {probe.backend_name:<24} | {str(probe.opened):<6} | "
                         f"{str(probe.frame_received):<5} | {size}")
    return "\n".join(lines)


if __name__ == "__main__":
    import os

    print("FairStrike camera diagnostic (no camera stays open after this finishes)")
    print("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS =", os.environ.get("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"))
    scan = scan_cameras()
    print(format_scan_report(scan))
    print()
    for item in scan:
        print(f"Camera index {item.index}: {item.status}")
