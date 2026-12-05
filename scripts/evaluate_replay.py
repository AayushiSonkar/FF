"""
scripts/evaluate_replay.py
Repeatable Phase 7 benchmark evaluating FairStrikePipeline across:
1. Real calibrated digital & physical board frames (latency + coin/striker detection).
2. A full chronological 10-scenario recorded AVI replay covering normal shots,
   fast shots, both players, both colours, multi-coin pocket, clean miss, confirmed foul,
   hand occlusion, baseline repositioning/wiggle, and consecutive shots.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.board.board_calibration import compute_calibration
from src.camera.replay_camera import ExpectedShot, ReplayCamera, evaluate_replay_sequence
from src.game_manager import create_game
from src.objects.coin_detection import detect_coins
from src.objects.striker_detection import detect_striker
from src.pipeline import FairStrikePipeline
from src.rules.rule_engine import RESULT_FOUL, RESULT_VALID
from tests.conftest import make_board


def run_benchmark() -> dict:
    # 1. Real calibrated board frames timing & detection summary
    real_cases = {
        "game_079": (True, 6, 6),
        "game_014": (True, 9, 5),
        "game_071": (True, 6, 6),
    }
    real_lats = []
    real_coin_tp = real_coin_fn = 0
    for gid, (exp_st, exp_blk, exp_wht) in real_cases.items():
        img = cv2.imread(str(ROOT / "data" / "games" / gid / "board_calibrated.jpg"))
        t0 = time.perf_counter()
        st = detect_striker(img)
        coins = detect_coins(img, exclude=[st.best] if st.best else [])
        real_lats.append((time.perf_counter() - t0) * 1000.0)
        obs_b = coins.counts.get("coin_black", 0)
        obs_w = coins.counts.get("coin_white", 0)
        real_coin_tp += min(obs_b, exp_blk) + min(obs_w, exp_wht)
        real_coin_fn += max(0, exp_blk - obs_b) + max(0, exp_wht - obs_w)

    # 2. Full 10-scenario chronological .avi replay benchmark
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        game = create_game(
            tmp_path,
            player1_id="aarushi", player1_name="Aarushi", player1_color="black",
            player2_id="deeksha", player2_name="DEEKSHA", player2_color="white",
            starting_player="player1",
        )
        cal = compute_calibration([[0, 0], [599, 0], [599, 599], [0, 599]])
        pipe = FairStrikePipeline(cal, game, games_dir=tmp_path)

        frames = []
        # S1 (P1): Normal shot pockets 1 black coin -> 1:0, retains P1
        for _ in range(4):
            frames.append(make_board(striker=(300, 520), coins=[("black", (160, 160)), ("black", (430, 160)), ("white", (420, 420)), ("white", (180, 420))]))
        for sxy, cxy in [((270, 450), (130, 130)), ((235, 370), (95, 95)), ((210, 310), (55, 55)), ((210, 305), None)]:
            cl = ([("black", cxy)] if cxy else []) + [("black", (430, 160)), ("white", (420, 420)), ("white", (180, 420))]
            frames.append(make_board(striker=sxy, coins=cl))
        for _ in range(6):
            frames.append(make_board(striker=(210, 305), coins=[("black", (430, 160)), ("white", (420, 420)), ("white", (180, 420))]))

        # Non-shot 1: P1 repositions/wiggles striker on baseline (4px shift) + 1 frame hand occlusion -> 0 shots
        frames.append(make_board(striker=(304, 520), coins=[("black", (430, 160)), ("white", (420, 420)), ("white", (180, 420))]))
        frames.append(make_board(striker=None, coins=[("black", (430, 160)), ("white", (420, 420)), ("white", (180, 420))]))
        for _ in range(4):
            frames.append(make_board(striker=(312, 520), coins=[("black", (430, 160)), ("white", (420, 420)), ("white", (180, 420))]))

        # S2 (P1): Fast shot (~98px initial frame) multi-coin (own black + opp white) -> 2:0, retains P1
        for sxy, cl in [
            ((345, 430), [("black", (465, 120)), ("white", (460, 460)), ("white", (180, 420))]),
            ((390, 330), [("black", (515, 75)), ("white", (510, 510)), ("white", (180, 420))]),
            ((420, 260), [("black", (546, 52)), ("white", (545, 545)), ("white", (180, 420))]),
            ((420, 255), [("white", (180, 420))]),
        ]:
            frames.append(make_board(striker=sxy, coins=cl))
        for _ in range(6):
            frames.append(make_board(striker=(420, 255), coins=[("white", (180, 420))]))

        # S3 (P1): Clean miss -> 2:0, turn -> P2
        for _ in range(4):
            frames.append(make_board(striker=(300, 520), coins=[("white", (180, 420))]))
        for sxy in [(300, 455), (300, 385), (300, 320)]:
            frames.append(make_board(striker=sxy, coins=[("white", (180, 420))]))
        for _ in range(6):
            frames.append(make_board(striker=(300, 315), coins=[("white", (180, 420))]))

        # Non-shot 2: Hand carry from P1 to P2 top baseline -> 0 phantom shots
        # S4 (P2): Fast shot pockets 1 white coin into bottom-left pocket -> 2:1, retains P2
        for _ in range(4):
            frames.append(make_board(striker=(300, 80), coins=[("white", (180, 420))]))
        for sxy, cl in [
            ((265, 165), [("white", (140, 465))]),
            ((220, 255), [("white", (95, 510))]),
            ((200, 310), [("white", (52, 548))]),
            ((200, 315), []),
        ]:
            frames.append(make_board(striker=sxy, coins=cl))
        for _ in range(6):
            frames.append(make_board(striker=(200, 315), coins=[]))

        # S5 (P2): Confirmed R001 foul (striker pocketed top-right) -> 2:0, turn -> P1
        for _ in range(4):
            frames.append(make_board(striker=(320, 80), coins=[]))
        for sxy in [(395, 70), (470, 60), (538, 50)]:
            frames.append(make_board(striker=sxy, coins=[]))
        for _ in range(6):
            frames.append(make_board(striker=None, coins=[]))

        vid = tmp_path / "phase7_benchmark.avi"
        wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (600, 600))
        for fr in frames:
            wr.write(fr)
        wr.release()

        cam = ReplayCamera(vid)
        assert cam.start()
        loaded = []
        while True:
            b = cam.read_pending_frames(max_batch=16)
            if not b:
                break
            loaded.extend(b)
        cam.release()

        expected = [
            ExpectedShot("player1", RESULT_VALID, ["black"], 1, 0, "player1"),
            ExpectedShot("player1", RESULT_VALID, ["black", "white"], 2, 0, "player1"),
            ExpectedShot("player1", RESULT_VALID, [], 2, 0, "player2"),
            ExpectedShot("player2", RESULT_VALID, ["white"], 2, 1, "player2"),
            ExpectedShot("player2", RESULT_FOUL, [], 2, 0, "player1", rule_id="R001"),
        ]
        rep = evaluate_replay_sequence(pipe, loaded, expected_shots=expected, already_warped=True)
        rep["real_frame_avg_ms"] = round(sum(real_lats) / len(real_lats), 2)
        rep["real_coin_detection_recall"] = round(real_coin_tp / (real_coin_tp + real_coin_fn), 3)
        return rep


if __name__ == "__main__":
    summary = run_benchmark()
    summary.pop("recorded_shots", None)
    for k, v in summary.items():
        print(f"{k}: {v}")
