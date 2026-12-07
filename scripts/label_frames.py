"""
scripts/label_frames.py

Goal 2 Phase 1 interactive click-labelling helper (OpenCV window, no Streamlit dependency).
Samples ~40 evenly spaced frames from a recorded video or image folder, optionally warps
them to the 600x600 top-down board view, and lets the user click striker + coins to
generate a ground-truth CSV and JSON file compatible with `scripts/eval_detection.py`.

Controls inside the OpenCV window:
  1 = active class Striker
  2 = active class Black coin
  3 = active class White coin
  4 = active class Queen
  u = undo last point on current frame
  n / Space = next frame
  s / Enter = save labels and exit
  q / Esc = quit without overwriting (saves if at least 1 frame labelled when pressing s)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.board.board_calibration import BOARD_VIEW_SIZE, compute_calibration
from src.board.board_detection import detect_board

CLASS_KEYS = {
    ord("1"): "striker",
    ord("2"): "black",
    ord("3"): "white",
    ord("4"): "queen",
}

CLASS_COLORS = {
    "striker": (255, 220, 0),
    "black": (255, 110, 40),
    "white": (255, 255, 255),
    "queen": (210, 40, 255),
}


def sample_frames(source: Path, count: int = 40, auto_warp: bool = False, corners_json: Optional[Path] = None) -> List[Tuple[str, int, np.ndarray]]:
    src = Path(source)
    raw_items: List[Tuple[str, int, np.ndarray]] = []
    if src.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in exts)
        if not files:
            raise RuntimeError(f"No images found in {src}")
        indices = np.linspace(0, len(files) - 1, min(count, len(files)), dtype=int)
        for idx in sorted(set(int(i) for i in indices)):
            img = cv2.imread(str(files[idx]))
            if img is not None:
                raw_items.append((files[idx].name, idx, img))
    elif src.is_file():
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {src}")
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            all_idxs = set(
                int(i) for i in np.linspace(0, max(0, total - 1), min(count, max(1, total)), dtype=int)
            ) if total > 0 else None
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if all_idxs is None or idx in all_idxs:
                    raw_items.append((str(idx), idx, frame))
                    if len(raw_items) >= count and all_idxs is None:
                        break
                idx += 1
        finally:
            cap.release()
    else:
        raise FileNotFoundError(f"Source not found: {src}")

    cal = None
    if corners_json is not None:
        data = json.loads(Path(corners_json).read_text(encoding="utf-8"))
        pts = data["corners"] if isinstance(data, dict) else data
        cal = compute_calibration(pts, BOARD_VIEW_SIZE)
    elif auto_warp and raw_items:
        det = detect_board(raw_items[0][2])
        if det.found and det.corners is not None:
            cal = compute_calibration(det.corners, BOARD_VIEW_SIZE)

    if cal is not None:
        return [(k, idx, cal.warp(img)) for k, idx, img in raw_items]
    return raw_items


def save_labels(labeled_frames: List[Dict], out_base: Path) -> Tuple[Path, Path]:
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_base.with_suffix(".json")
    csv_path = out_base.with_suffix(".csv")

    json_path.write_text(json.dumps({"frames": labeled_frames}, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "kind", "x", "y"])
        for fr in labeled_frames:
            fk = fr["frame"]
            if fr.get("striker"):
                w.writerow([fk, "striker", fr["striker"][0], fr["striker"][1]])
            for c in fr.get("coins", []):
                w.writerow([fk, c["colour"], c["x"], c["y"]])
    return json_path, csv_path


def run_interactive_labeller(source: Path, out_path: Path, count: int = 40, auto_warp: bool = False, corners_json: Optional[Path] = None) -> None:
    items = sample_frames(source, count=count, auto_warp=auto_warp, corners_json=corners_json)
    if not items:
        raise RuntimeError("No frames available to label.")

    active_cls = "black"
    points_by_idx: Dict[int, List[Tuple[str, float, float]]] = {i: [] for i in range(len(items))}
    cur = 0
    win = "FairStrike Labeller (1=Striker 2=Black 3=White 4=Queen | u=Undo n=Next s=Save)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points_by_idx[cur].append((active_cls, float(x), float(y)))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    try:
        while True:
            fkey, fidx, img = items[cur]
            canvas = img.copy()
            for cls_name, px, py in points_by_idx[cur]:
                col = CLASS_COLORS[cls_name]
                cv2.circle(canvas, (int(round(px)), int(round(py))), 8, col, 2)
                cv2.putText(canvas, cls_name[0].upper(), (int(round(px)) + 9, int(round(py)) + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
            cv2.putText(
                canvas,
                f"Frame {cur+1}/{len(items)} ({fkey}) | Active=[{active_cls.upper()}] | pts={len(points_by_idx[cur])}",
                (8, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 180),
                1,
            )
            cv2.imshow(win, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in CLASS_KEYS:
                active_cls = CLASS_KEYS[key]
            elif key == ord("u") and points_by_idx[cur]:
                points_by_idx[cur].pop()
            elif key in (ord("n"), ord(" ")) and cur < len(items) - 1:
                cur += 1
            elif key == ord("p") and cur > 0:
                cur -= 1
            elif key in (ord("s"), 13):
                break
            elif key in (ord("q"), 27):
                return
    finally:
        cv2.destroyWindow(win)

    payload = []
    for i, (fkey, fidx, _) in enumerate(items):
        pts = points_by_idx[i]
        if not pts:
            continue
        striker = next(([px, py] for cls_n, px, py in pts if cls_n == "striker"), None)
        coins = [{"x": px, "y": py, "colour": cls_n} for cls_n, px, py in pts if cls_n != "striker"]
        payload.append({"frame": fkey, "frame_index": fidx, "striker": striker, "coins": coins})
    jpath, cpath = save_labels(payload, out_path)
    print(f"Saved {len(payload)} labelled frames to {jpath} and {cpath}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive click-labeller for ~40 FairStrike evaluation frames")
    parser.add_argument("--source", required=True, type=Path, help="Recorded video file or folder of frames")
    parser.add_argument("--out", required=True, type=Path, help="Output base path (writes .json and .csv)")
    parser.add_argument("--count", type=int, default=40, help="Number of frames to sample")
    parser.add_argument("--auto-warp", action="store_true", help="Warp frames via detect_board before labelling")
    parser.add_argument("--corners", type=Path, default=None, help="Optional board_corners.json for warping")
    args = parser.parse_args(argv)
    run_interactive_labeller(args.source, args.out, count=args.count, auto_warp=args.auto_warp, corners_json=args.corners)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
