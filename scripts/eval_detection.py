"""
scripts/eval_detection.py

Goal 2 Phase 1 CLI evaluation harness: runs striker, coin (black/white/queen),
and tracker evaluation against CSV or JSON ground-truth labels and prints per-class
precision, recall, mean position error (px), count MAE, and ID switches.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection_eval import evaluate_detection_set, format_eval_report, load_labels


def _load_corners(path: Optional[Path]):
    if path is None:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "corners" in data:
        return data["corners"]
    return list(data)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate FairStrike coin/striker detection & tracking accuracy")
    parser.add_argument("--frames", type=Path, default=None, help="Video file, frame directory, or single image")
    parser.add_argument("--labels", required=True, type=Path, help="Ground-truth CSV or JSON labels file")
    parser.add_argument("--corners", type=Path, default=None, help="Optional board_corners.json for unwarped source")
    parser.add_argument("--failures-dir", type=Path, default=None, help="Directory to save annotated failure images")
    parser.add_argument("--radius", type=float, default=28.0, help="Match threshold radius in pixels")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON summary output path")
    args = parser.parse_args(argv)

    gt_frames = load_labels(args.labels)
    report = evaluate_detection_set(
        gt_frames,
        source=args.frames,
        corners=_load_corners(args.corners),
        root_dir=args.labels.parent,
        match_radius_px=args.radius,
        failures_dir=args.failures_dir,
    )
    print(format_eval_report(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
