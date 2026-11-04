"""
FairStrike - phone_camera.py
Low-level OpenCV video source (laptop webcam, a phone exposed as a Windows webcam, or a network URL).

Important facts (no fake claims):
- FairStrike does NOT create the phone-to-PC connection. A phone camera app (for example the free
  DroidCam) must first expose the phone as a Windows webcam (or as a network stream).
- OpenCV can report a device as "opened" while still delivering no frames. Therefore every
  source is only treated as working after a real frame has been received.
- No single Windows backend works for every device, so several backends are tried.

Creating a PhoneCamera never opens a camera. The camera opens only when open() is called.
"""

from __future__ import annotations

import os

# Optional OpenCV setting for the Windows Media Foundation (MSMF) backend. Some virtual cameras
# fail to deliver frames while MSMF hardware transforms are enabled. This must be set BEFORE
# OpenCV is imported, and an existing user value is never overridden.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Callable, List, Optional, Tuple, Union  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

Source = Union[int, str]
CaptureFactory = Callable[[Source, Optional[int]], "cv2.VideoCapture"]
SleepFunction = Callable[[float], None]


@dataclass(frozen=True)
class Backend:
    """A capture backend. `api=None` means OpenCV's default selection."""

    name: str
    api: Optional[int]


BACKEND_MSMF = Backend("Media Foundation (MSMF)", cv2.CAP_MSMF)
BACKEND_DSHOW = Backend("DirectShow", cv2.CAP_DSHOW)
BACKEND_FFMPEG = Backend("FFmpeg (network stream)", cv2.CAP_FFMPEG)
BACKEND_DEFAULT = Backend("OpenCV default", None)


def candidate_backends(source: Source, is_windows: Optional[bool] = None) -> List[Backend]:
    """Backends to try for a source, in order. Nothing is forced blindly."""
    if isinstance(source, str):
        return [BACKEND_FFMPEG, BACKEND_DEFAULT]
    windows = (os.name == "nt") if is_windows is None else is_windows
    if windows:
        return [BACKEND_MSMF, BACKEND_DSHOW, BACKEND_DEFAULT]
    return [BACKEND_DEFAULT]


def default_capture_factory(source: Source, api: Optional[int]) -> "cv2.VideoCapture":
    """Create a cv2.VideoCapture with the given backend (or the default one)."""
    if api is None:
        return cv2.VideoCapture(source)
    return cv2.VideoCapture(source, api)


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of testing one source with one backend."""

    source: Source
    backend_name: str
    opened: bool
    frame_received: bool
    width: int = 0
    height: int = 0
    message: str = ""


class PhoneCamera:
    """One OpenCV capture: open / read / release."""

    def __init__(
        self,
        source: Source = 0,
        backend: Optional[Backend] = None,
        capture_factory: Optional[CaptureFactory] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        self.source = source
        self.backend = backend or BACKEND_DEFAULT
        self._factory = capture_factory or default_capture_factory
        self._width = width
        self._height = height
        self._capture = None

    def open(self) -> bool:
        """Try to open the source. Returns False on failure (never raises).

        True only means the device opened. It does NOT prove that frames arrive.
        """
        self.release()
        try:
            capture = self._factory(self.source, self.backend.api)
        except Exception:
            self._capture = None
            return False

        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            self._capture = None
            return False

        try:
            if self._width:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            if self._height:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        except Exception:
            pass
        self._capture = capture
        return True

    def is_opened(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return (success, frame). Never raises."""
        if not self.is_opened():
            return False, None
        try:
            ok, frame = self._capture.read()
        except Exception:
            return False, None
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            return False, None
        return True, frame

    def read_first_frame(
        self, attempts: int = 5, delay: float = 0.1, sleep: SleepFunction = time.sleep
    ) -> Optional[np.ndarray]:
        """Try several reads (cameras need a moment to warm up). None if no frame ever arrives."""
        for attempt in range(max(1, attempts)):
            ok, frame = self.read()
            if ok:
                return frame
            if attempt < attempts - 1:
                sleep(delay)
        return None

    def release(self) -> None:
        """Release the camera. Calling it twice is safe."""
        capture, self._capture = self._capture, None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass


def probe_source(
    source: Source,
    backend: Backend,
    capture_factory: Optional[CaptureFactory] = None,
    attempts: int = 5,
    delay: float = 0.1,
    sleep: SleepFunction = time.sleep,
) -> ProbeResult:
    """Open a source with one backend, try to read a frame, and ALWAYS release it again."""
    camera = PhoneCamera(source, backend, capture_factory)
    try:
        if not camera.open():
            return ProbeResult(source, backend.name, False, False, message="Device could not be opened.")
        frame = camera.read_first_frame(attempts, delay, sleep)
        if frame is None:
            return ProbeResult(source, backend.name, True, False,
                               message="Device opened, but no frame was received.")
        height, width = frame.shape[:2]
        return ProbeResult(source, backend.name, True, True, width, height, "Frame received.")
    finally:
        camera.release()
