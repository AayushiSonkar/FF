"""
src/detection_eval.py

Goal 2 Phase 1 evaluation harness (pure measurement; no detection logic changes).
Computes per-class (striker, black, white, queen) precision, recall, F1,
mean position error (px), per-frame coin-count MAE, and tracking ID switches,
and optionally saves annotated failure frames.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.board.board_calibration import BOARD_VIEW_SIZE, compute_calibration
from src.objects.coin_detection import detect_coins
from src.objects.detection_common import Detection, KIND_COIN_BLACK, KIND_COIN_WHITE, KIND_QUEEN, KIND_STRIKER, distance
from src.objects.striker_detection import detect_striker
from src.tracking.object_tracker import ObjectTracker

CLASSES = ("striker", "black", "white", "queen")

CLASS_ALIASES = {
    "striker": "striker",
    "black": "black",
    "coin_black": "black",
    "white": "white",
    "coin_white": "white",
    "queen": "queen",
    "red": "queen",
}


def normalize_class(raw: str) -> str:
    clean = str(raw or "").strip().lower()
    if clean not in CLASS_ALIASES:
        raise ValueError(f"Unsupported object class/colour: {raw!r}")
    return CLASS_ALIASES[clean]


@dataclass
class LabeledObject:
    kind: str  # striker | black | white | queen
    x: float
    y: float
    object_id: Optional[int] = None


@dataclass
class FrameGroundTruth:
    frame_key: str  # filename stem/name or numeric index string
    frame_index: int
    objects: List[LabeledObject] = field(default_factory=list)
    image_path: Optional[Path] = None


def load_labels(labels_path: Path) -> List[FrameGroundTruth]:
    """Load CSV (`frame,kind,x,y[,object_id]`) or JSON ground-truth labels."""
    path = Path(labels_path)
    if not path.exists():
        raise FileNotFoundError(f"Labels file not found: {path}")

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data.get("frames", data) if isinstance(data, dict) else data
        out: List[FrameGroundTruth] = []
        for idx, item in enumerate(entries):
            key = str(item.get("frame", idx))
            f_idx = int(item.get("frame_index", idx))
            objs: List[LabeledObject] = []
            st_pt = item.get("striker")
            if st_pt is not None and len(st_pt) >= 2:
                objs.append(LabeledObject("striker", float(st_pt[0]), float(st_pt[1])))
            for c in item.get("coins", []):
                clr = normalize_class(c.get("colour") or c.get("color") or c.get("kind") or "")
                objs.append(
                    LabeledObject(
                        clr,
                        float(c["x"]),
                        float(c["y"]),
                        object_id=int(c["id"]) if "id" in c and c["id"] is not None else None,
                    )
                )
            for o in item.get("objects", []):
                clr = normalize_class(o.get("kind") or o.get("colour") or o.get("color") or "")
                objs.append(
                    LabeledObject(
                        clr,
                        float(o["x"]),
                        float(o["y"]),
                        object_id=int(o["id"]) if "id" in o and o["id"] is not None else None,
                    )
                )
            img_p = Path(item["image_path"]) if item.get("image_path") else None
            out.append(FrameGroundTruth(frame_key=key, frame_index=f_idx, objects=objs, image_path=img_p))
        return out

    # CSV format: frame,kind(or colour),x,y[,object_id]
    by_frame: Dict[str, List[LabeledObject]] = {}
    order: List[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Labels CSV has no header: {path}")
        for raw in reader:
            row = {k.strip().lower(): (v or "").strip() for k, v in raw.items() if k is not None}
            fkey = row.get("frame") or row.get("image") or row.get("frame_id") or ""
            if not fkey:
                continue
            cls_raw = row.get("kind") or row.get("colour") or row.get("color") or row.get("class") or ""
            if not cls_raw:
                continue
            oid = int(row["object_id"]) if row.get("object_id") else None
            obj = LabeledObject(normalize_class(cls_raw), float(row["x"]), float(row["y"]), object_id=oid)
            if fkey not in by_frame:
                by_frame[fkey] = []
                order.append(fkey)
            by_frame[fkey].append(obj)

    return [
        FrameGroundTruth(
            frame_key=k,
            frame_index=(int(k) if k.isdigit() else idx),
            objects=by_frame[k],
        )
        for idx, k in enumerate(order)
    ]


def _match_predictions(
    gts: List[LabeledObject],
    preds: List[Tuple[str, Tuple[float, float]]],
    max_dist_px: float = 28.0,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """Min-distance greedy bipartite match within `max_dist_px`."""
    pairs = []
    for gi, gt in enumerate(gts):
        for pi, (p_cls, p_xy) in enumerate(preds):
            if gt.kind != p_cls:
                continue
            d = distance((gt.x, gt.y), p_xy)
            if d <= max_dist_px:
                pairs.append((d, gi, pi))
    pairs.sort()
    used_g, used_p = set(), set()
    matched: List[Tuple[int, int, float]] = []
    for d, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched.append((gi, pi, d))
    unmatched_gt = [i for i in range(len(gts)) if i not in used_g]
    unmatched_pred = [i for i in range(len(preds)) if i not in used_p]
    return matched, unmatched_gt, unmatched_pred


def _draw_failure_annotation(
    board_bgr: np.ndarray,
    gts: List[LabeledObject],
    preds: List[Tuple[str, Tuple[float, float]]],
    matched_gt: set,
    matched_pred: set,
    title: str,
) -> np.ndarray:
    canvas = board_bgr.copy()
    cls_colors = {
        "striker": (255, 220, 0),
        "black": (255, 120, 60),
        "white": (255, 255, 255),
        "queen": (200, 50, 255),
    }
    for i, gt in enumerate(gts):
        x, y = int(round(gt.x)), int(round(gt.y))
        ok = i in matched_gt
        col = (0, 220, 0) if ok else (0, 0, 255)
        cv2.drawMarker(canvas, (x, y), col, cv2.MARKER_CROSS, 14, 2)
        if not ok:
            cv2.putText(canvas, f"FN:{gt.kind[0].upper()}", (x + 8, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    for j, (pcls, pxy) in enumerate(preds):
        x, y = int(round(pxy[0])), int(round(pxy[1]))
        ok = j in matched_pred
        col = cls_colors.get(pcls, (200, 200, 200)) if ok else (0, 140, 255)
        cv2.circle(canvas, (x, y), 14, col, 2)
        if not ok:
            cv2.putText(canvas, f"FP:{pcls[0].upper()}", (x + 8, y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 140, 255), 1)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(canvas, title[:95], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 230, 230), 1)
    return canvas


def _resolve_frames(
    source: Optional[Path],
    gt_frames: List[FrameGroundTruth],
    *,
    corners: Optional[Sequence[Sequence[float]]] = None,
    root_dir: Optional[Path] = None,
) -> List[Tuple[FrameGroundTruth, np.ndarray]]:
    cal = compute_calibration(corners, BOARD_VIEW_SIZE) if corners is not None else None

    if source is None:
        resolved: List[Tuple[FrameGroundTruth, np.ndarray]] = []
        for gt in gt_frames:
            if gt.image_path is None:
                raise ValueError(f"Frame {gt.frame_key} has no image_path and --frames was omitted.")
            p = gt.image_path if gt.image_path.is_absolute() else ((root_dir or Path(".")) / gt.image_path)
            img = cv2.imread(str(p))
            if img is None:
                raise FileNotFoundError(f"Failed to read frame image: {p}")
            if cal is not None:
                img = cal.warp(img)
            resolved.append((gt, img))
        return resolved

    src = Path(source)
    if src.is_file() and src.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
        img = cv2.imread(str(src))
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {src}")
        if cal is not None:
            img = cal.warp(img)
        return [(gt_frames[0], img)]

    if src.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        files = {p.name: p for p in sorted(src.iterdir()) if p.suffix.lower() in exts}
        stems = {p.stem: p for p in files.values()}
        ordered_files = sorted(files.values())
        resolved = []
        for gt in gt_frames:
            fp = files.get(gt.frame_key) or stems.get(gt.frame_key)
            if fp is None and gt.frame_key.isdigit():
                idx = int(gt.frame_key)
                if 0 <= idx < len(ordered_files):
                    fp = ordered_files[idx]
            if fp is None:
                raise FileNotFoundError(f"Frame '{gt.frame_key}' not found in folder {src}")
            img = cv2.imread(str(fp))
            if img is None:
                raise FileNotFoundError(f"Could not read image: {fp}")
            if cal is not None:
                img = cal.warp(img)
            resolved.append((gt, img))
        return resolved

    if src.is_file():
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {src}")
        wanted = {gt.frame_index: gt for gt in gt_frames}
        resolved = []
        try:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx in wanted:
                    img = cal.warp(frame) if cal is not None else frame
                    resolved.append((wanted[idx], img))
                idx += 1
        finally:
            cap.release()
        return resolved

    raise FileNotFoundError(f"Source not found: {src}")


def evaluate_detection_set(
    gt_frames: List[FrameGroundTruth],
    *,
    source: Optional[Path] = None,
    corners: Optional[Sequence[Sequence[float]]] = None,
    root_dir: Optional[Path] = None,
    match_radius_px: float = 28.0,
    failures_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run baseline striker+coin detectors and ObjectTracker over labeled frames and compute metrics."""
    pairs = _resolve_frames(source, gt_frames, corners=corners, root_dir=root_dir)
    tracker = ObjectTracker()

    stats: Dict[str, Dict[str, Any]] = {
        cls: {"tp": 0, "fp": 0, "fn": 0, "errors": [], "count_abs_errs": []}
        for cls in CLASSES
    }
    total_coin_count_errs: List[int] = []
    id_switches = 0
    prev_gt_track: Dict[int, int] = {}
    per_frame_reports: List[Dict[str, Any]] = []

    if failures_dir is not None:
        Path(failures_dir).mkdir(parents=True, exist_ok=True)

    for step_idx, (gt, board) in enumerate(pairs, start=1):
        sr = detect_striker(board)
        exclude = [sr.best] if sr.best is not None else []
        cr = detect_coins(board, exclude=exclude)

        preds: List[Tuple[str, Tuple[float, float]]] = []
        dets: List[Detection] = []
        if sr.best is not None:
            preds.append(("striker", sr.best.center))
            dets.append(sr.best)
        for c in cr.coins:
            c_cls = normalize_class(c.kind)
            preds.append((c_cls, c.center))
            dets.append(c)

        tracks = tracker.update(dets, step_idx)
        visible_tracks = [t for t in tracks if t.visible]

        matched, unmatched_gt, unmatched_pred = _match_predictions(gt.objects, preds, max_dist_px=match_radius_px)
        matched_gt_idx = {g for g, _, _ in matched}
        matched_pred_idx = {p for _, p, _ in matched}

        for g_idx, p_idx, err in matched:
            cls = gt.objects[g_idx].kind
            stats[cls]["tp"] += 1
            stats[cls]["errors"].append(err)
            # ID switch tracking when labelled object_id is provided across frames
            gt_obj = gt.objects[g_idx]
            if gt_obj.object_id is not None and visible_tracks:
                p_xy = preds[p_idx][1]
                nearest_t = min(visible_tracks, key=lambda t: distance(t.position, p_xy))
                if distance(nearest_t.position, p_xy) <= 8.0:
                    oid = int(gt_obj.object_id)
                    if oid in prev_gt_track and prev_gt_track[oid] != nearest_t.track_id:
                        id_switches += 1
                    prev_gt_track[oid] = nearest_t.track_id

        for g_idx in unmatched_gt:
            stats[gt.objects[g_idx].kind]["fn"] += 1
        for p_idx in unmatched_pred:
            stats[preds[p_idx][0]]["fp"] += 1

        gt_counts = {c: sum(1 for o in gt.objects if o.kind == c) for c in CLASSES}
        pred_counts = {c: sum(1 for p_cls, _ in preds if p_cls == c) for c in CLASSES}
        for c in CLASSES:
            stats[c]["count_abs_errs"].append(abs(pred_counts[c] - gt_counts[c]))
        gt_coins_total = gt_counts["black"] + gt_counts["white"] + gt_counts["queen"]
        pred_coins_total = pred_counts["black"] + pred_counts["white"] + pred_counts["queen"]
        total_coin_count_errs.append(abs(pred_coins_total - gt_coins_total))

        frame_failed = bool(unmatched_gt or unmatched_pred)
        if frame_failed and failures_dir is not None:
            ann = _draw_failure_annotation(
                board,
                gt.objects,
                preds,
                matched_gt_idx,
                matched_pred_idx,
                title=f"{gt.frame_key} | GT b={gt_counts['black']},w={gt_counts['white']},q={gt_counts['queen']} vs Pred b={pred_counts['black']},w={pred_counts['white']},q={pred_counts['queen']}",
            )
            safe_name = str(gt.frame_key).replace("/", "_").replace("\\", "_")
            cv2.imwrite(str(Path(failures_dir) / f"fail_{step_idx:03d}_{safe_name}.jpg"), ann)

        per_frame_reports.append({
            "frame_key": gt.frame_key,
            "gt_counts": gt_counts,
            "pred_counts": pred_counts,
            "tp": len(matched),
            "fp": len(unmatched_pred),
            "fn": len(unmatched_gt),
        })

    summary_classes: Dict[str, Dict[str, Any]] = {}
    for cls in CLASSES:
        tp = stats[cls]["tp"]
        fp = stats[cls]["fp"]
        fn = stats[cls]["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        errs = stats[cls]["errors"]
        mean_err = float(sum(errs) / len(errs)) if errs else 0.0
        cnt_errs = stats[cls]["count_abs_errs"]
        cnt_mae = float(sum(cnt_errs) / len(cnt_errs)) if cnt_errs else 0.0
        summary_classes[cls] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "mean_pos_err_px": round(mean_err, 2),
            "count_mae": round(cnt_mae, 3),
        }

    total_coin_mae = float(sum(total_coin_count_errs) / len(total_coin_count_errs)) if total_coin_count_errs else 0.0
    return {
        "frames_evaluated": len(pairs),
        "classes": summary_classes,
        "total_coin_count_mae": round(total_coin_mae, 3),
        "id_switches": id_switches,
        "per_frame": per_frame_reports,
    }


def format_eval_report(report: Dict[str, Any]) -> str:
    lines = [
        f"Detection Evaluation ({report['frames_evaluated']} frame(s)) | "
        f"Total Coin Count MAE={report['total_coin_count_mae']} | Tracking ID Switches={report['id_switches']}",
        "class   | TP | FP | FN | precision | recall |   F1   | mean_err_px | count_MAE",
        "-" * 78,
    ]
    for cls in CLASSES:
        c = report["classes"][cls]
        lines.append(
            f"{cls:<7} | {c['tp']:>2} | {c['fp']:>2} | {c['fn']:>2} | "
            f"{c['precision']:>9.3f} | {c['recall']:>6.3f} | {c['f1']:>6.3f} | "
            f"{c['mean_pos_err_px']:>11.2f} | {c['count_mae']:>9.3f}"
        )
    return "\n".join(lines)
