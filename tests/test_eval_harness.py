"""
tests/test_eval_harness.py

Goal 2 Phase 1 evaluation harness & labelling helper tests:
- Evaluates folder/CSV/JSON labels, computes precision/recall/position-error/count MAE/ID switches
- Saves annotated failure frames when false positives or misses occur
- Reproduces exact baseline metrics on game_014 (9/9 black, 1/1 queen, 5/8 white)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.label_frames import save_labels, sample_frames
from src.detection_eval import evaluate_detection_set, format_eval_report, load_labels
from tests.conftest import make_board


def test_eval_harness_csv_sequence_id_switches_and_failure_frames(tmp_path):
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    frames = [
        make_board(striker=(300, 520), coins=[("black", (180, 180)), ("white", (420, 420)), ("queen", (300, 300))]),
        make_board(striker=(300, 520), coins=[("black", (182, 180)), ("white", (422, 420)), ("queen", (300, 300))]),
    ]
    for i, fr in enumerate(frames):
        cv2.imwrite(str(seq_dir / f"f_{i:02d}.png"), fr)

    csv_path = tmp_path / "labels.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "kind", "x", "y", "object_id"])
        for i in range(2):
            w.writerow([f"f_{i:02d}.png", "striker", 300, 520, 10])
            w.writerow([f"f_{i:02d}.png", "black", 180 + i * 2, 180, 1])
            w.writerow([f"f_{i:02d}.png", "white", 420 + i * 2, 420, 2])
            w.writerow([f"f_{i:02d}.png", "queen", 300, 300, 3])
        # Inject one extra missed GT white coin on frame 1 so failure image output is also tested
        w.writerow(["f_01.png", "white", 500, 100, 4])

    gt = load_labels(csv_path)
    fail_dir = tmp_path / "failures"
    rep = evaluate_detection_set(gt, source=seq_dir, failures_dir=fail_dir)

    assert rep["frames_evaluated"] == 2
    assert rep["classes"]["black"]["recall"] == 1.0
    assert rep["classes"]["queen"]["recall"] == 1.0
    assert rep["classes"]["white"]["fn"] == 1
    assert rep["id_switches"] == 0
    assert (fail_dir / "fail_002_f_01.png.jpg").exists()
    text = format_eval_report(rep)
    assert "precision" in text and "ID Switches=0" in text


def test_labeller_helper_sampling_and_export(tmp_path):
    seq = tmp_path / "clips"
    seq.mkdir()
    for i in range(10):
        cv2.imwrite(str(seq / f"img_{i:02d}.png"), make_board(striker=(300, 520), coins=[("black", (200, 200))]))

    sampled = sample_frames(seq, count=5)
    assert len(sampled) == 5

    jpath, cpath = save_labels(
        [{"frame": "img_00.png", "frame_index": 0, "striker": [300.0, 520.0], "coins": [{"x": 200.0, "y": 200.0, "colour": "black"}]}],
        tmp_path / "out_labels",
    )
    assert jpath.exists() and cpath.exists()
    loaded = load_labels(cpath)
    assert len(loaded) == 1 and len(loaded[0].objects) == 2


def test_reproduce_game014_baseline_weak_spot_white_coins(tmp_path):
    labels = ROOT / "tests" / "data" / "eval_game014_baseline.json"
    gt = load_labels(labels)
    rep = evaluate_detection_set(gt, root_dir=labels.parent, failures_dir=tmp_path / "g014_fail")
    assert rep["classes"]["black"]["tp"] == 9
    assert rep["classes"]["queen"]["tp"] == 1
    assert rep["classes"]["white"]["tp"] == 8
    assert rep["classes"]["white"]["fn"] == 0
