"""
FairStrike - diagnostics/camera_snapshots.py
Temporary, read-only, STANDALONE tool. It imports nothing from the FairStrike project.

For every camera index and backend that opens, it saves ONE real picture and builds a contact sheet, so you can
SEE which index is the laptop webcam and which one is the DroidCam phone camera. "Frame received" does not
prove the picture is the phone view: DroidCam sends a "Start DroidCam" placeholder picture when it is not streaming.

Two frames are taken 1 second apart. A live camera shows small pixel changes (sensor noise); a placeholder or a
frozen image does not. This is only a HINT, look at the pictures yourself.

Usage (project root, .venv active, Windows Camera app closed, DroidCam client started):
  python diagnostics\\camera_snapshots.py
  python diagnostics\\camera_snapshots.py --indices 0 1

Output folder: diagnostics\\snapshots\\<date_time>\\  (contact_sheet.jpg + one JPG per camera). Nothing is uploaded.
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # same setting FairStrike uses

import cv2  # noqa: E402
import numpy as np  # noqa: E402

BACKENDS = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW), ("DEFAULT", cv2.CAP_ANY)]
LIVE_THRESHOLD = 1.0  # mean absolute pixel difference between two frames 1 s apart


def capture_two_frames(index, api, factory=cv2.VideoCapture, sleep=time.sleep, warmup=10, gap=1.0):
    """Return (opened, frame1, frame2, error). The camera is ALWAYS released."""
    capture = None
    try:
        capture = factory(index, api)
        if not capture.isOpened():
            return False, None, None, ""
        first = None
        for _ in range(warmup):
            ok, frame = capture.read()
            if ok and frame is not None and frame.size:
                first = frame
                break
            sleep(0.2)
        if first is None:
            return True, None, None, "opened but no frame"
        sleep(gap)
        ok, second = capture.read()
        return True, first.copy(), (second.copy() if ok and second is not None else None), ""
    except Exception as error:
        return False, None, None, f"{type(error).__name__}: {error}"
    finally:
        if capture is not None:
            capture.release()


def motion_hint(first, second):
    if first is None or second is None:
        return "n/a"
    a = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(second, cv2.COLOR_BGR2GRAY).astype(np.float32)
    difference = float(np.abs(a - b).mean())
    label = "LIVE-LOOKING" if difference >= LIVE_THRESHOLD else "STATIC (placeholder-like or frozen)"
    return f"{label}, change={difference:.2f}"


def label_tile(frame, text, size=(320, 240)):
    tile = cv2.resize(frame, size)
    cv2.rectangle(tile, (0, 0), (size[0], 22), (0, 0, 0), -1)
    cv2.putText(tile, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return tile


def build_contact_sheet(tiles, columns=3, size=(320, 240)):
    if not tiles:
        return None
    blank = np.zeros((size[1], size[0], 3), np.uint8)
    rows = []
    for start in range(0, len(tiles), columns):
        row = tiles[start:start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def run(indices, output_root, factory=cv2.VideoCapture, sleep=time.sleep):
    folder = Path(output_root) / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    tiles, lines = [], []
    for index in indices:
        for name, api in BACKENDS:
            opened, first, second, error = capture_two_frames(index, api, factory, sleep)
            if not opened:
                lines.append(f"index {index} {name:<7}: not opened {error}")
                continue
            if first is None:
                lines.append(f"index {index} {name:<7}: opened, NO frame {error}")
                continue
            hint = motion_hint(first, second)
            path = folder / f"cam{index}_{name}.jpg"
            cv2.imwrite(str(path), first)
            tiles.append(label_tile(first, f"idx {index} {name}"))
            lines.append(f"index {index} {name:<7}: frame {first.shape[1]}x{first.shape[0]} | {hint} | saved {path.name}")
    sheet = build_contact_sheet(tiles)
    if sheet is not None:
        cv2.imwrite(str(folder / "contact_sheet.jpg"), sheet)
    return folder, lines, sheet is not None


if __name__ == "__main__":
    wanted = [int(v) for v in sys.argv[sys.argv.index("--indices") + 1:]] if "--indices" in sys.argv else [0, 1, 2]
    out_folder, report, has_sheet = run(wanted, Path(__file__).resolve().parent / "snapshots")
    print("\n".join(report))
    print(f"\nPictures saved in: {out_folder}")
    print("Open contact_sheet.jpg and look: which tile is the room (laptop webcam), which is the phone view,"
          if has_sheet else "No camera delivered a frame.")
    if has_sheet:
        print("and which one shows the 'Start DroidCam' placeholder.")
